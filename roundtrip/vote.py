#!/usr/bin/env python3
"""A round's tags by vote: a tag stays where two of three labellers put the same kind at the same place. CPU.

    python -m roundtrip.vote --rt $MELATI_DATA/expr/rt2 --labels h0/split_train.jsonl --labels h0/split_test.jsonl \
        --second h1/split_train.jsonl --second h1/split_test.jsonl --out $MELATI_DATA/expr/rt6

The three labellers of a row are the pseudo-labels (the row's own tagged text) and two STTs that never trained on
its recording (two cross-fold Whispers on a source neither saw). roundtrip/merge.py keeps a pseudo-label one STT
confirms. With two STTs the pseudo-label is one voter of three, so a sound both STTs write where the thresholds
missed it is kept, and a pseudo-label neither writes is dropped. Each STT's tags are mapped onto the row's own words
(merge.slot_map); an STT whose transcript is further than --min-ratio from the reference casts no vote in that row.

Only kinds two labellers agree on over rows are voted on: Cohen's kappa of --min-kappa or more for at least one of
the three pairs (roundtrip/kappa.py's measure). With --outside (roundtrip/outside.py score's file) and --outside-vote
(the vote's name there), a kind an outside labeller writes is voted on only if the same vote, run on that labeller's
clips, agrees with it at a mean kappa of --outside-floor or more; a kind of --outside-kinds the outside set holds
too few of to measure is not voted on either. Writes <out>/meta.parquet (tagged_text, the old one as
tagged_text_v2) and <out>/vote.json: per kind the three kappas, the tags before and after, and who voted for the
kept ones.
"""
import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from roundtrip.kappa import kappa
from roundtrip.merge import parse, prosody_tags, render, slot_map
from roundtrip.tags import EMOTIONS

NAMES = ("pseudo", "stt_a", "stt_b")


def on_ref(ref_words, hyp, min_ratio):
    """An STT's tags on the reference's words, or None when its transcript is too far from them."""
    hw, hp, hs = parse(hyp)
    m, ratio = slot_map(ref_words, hw)
    if ratio < min_ratio:
        return None
    return [(m[s], k) for s, k in hp], [(lab, m[a], max(m[a], m[b + 1] - 1)) for lab, a, b in hs]


def vote_row(ref, hyps, kinds, slack=2, min_ratio=0.6, need=2):
    """-> (text, who): the reference's words with the tags `need` voters agree on, and for each kept tag the voters
    behind it (a tuple of indices into NAMES). The place and extent are the first agreeing voter's."""
    rw, rp, rs = parse(ref)
    voters = [(0, rp, rs)]
    for n, h in enumerate(hyps, 1):
        v = on_ref(rw, h, min_ratio) if h is not None else None
        if v is not None:
            voters.append((n, *v))
    points, scopes, who = [], [], []
    used = [set() for _ in voters]
    for i, (n, pts, _) in enumerate(voters):
        for j, (s, k) in enumerate(pts):
            if j in used[i] or k not in kinds:
                continue
            agree = [n]
            for i2 in range(i + 1, len(voters)):
                j2 = next((j2 for j2, (s2, k2) in enumerate(voters[i2][1])
                           if j2 not in used[i2] and k2 == k and abs(s2 - s) <= slack), None)
                if j2 is not None:
                    used[i2].add(j2); agree.append(voters[i2][0])
            if len(agree) >= need:
                points.append((s, k)); who.append((k, tuple(agree)))
    used = [set() for _ in voters]
    for i, (n, _, scs) in enumerate(voters):
        for j, (lab, a, b) in enumerate(scs):
            if j in used[i] or lab not in kinds:
                continue
            agree = [n]
            for i2 in range(i + 1, len(voters)):
                j2 = next((j2 for j2, (l2, a2, b2) in enumerate(voters[i2][2])
                           if j2 not in used[i2] and l2 == lab and a2 <= b and a <= b2), None)
                if j2 is not None:
                    used[i2].add(j2); agree.append(voters[i2][0])
            if len(agree) >= need:
                scopes.append((lab, a, b, tuple(agree)))
    # emotion scopes never share a word: the one with more voters stays, then the earlier one
    kept = []
    for lab, a, b, ag in sorted(scopes, key=lambda x: (-len(x[3]), x[1])):
        if lab in EMOTIONS and any(l2 in EMOTIONS and a2 <= b and a <= b2 for l2, a2, b2, _ in kept):
            continue
        kept.append((lab, a, b, ag))
    who += [(lab, ag) for lab, _, _, ag in kept]
    return render(rw, sorted(points), [x[:3] for x in kept]), who, len(voters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--labels", action="append", required=True, help="eval/<name>/*.jsonl of the first STT")
    ap.add_argument("--second", action="append", required=True, help="eval/<name>/*.jsonl of the second STT")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-kappa", type=float, default=0.4)
    ap.add_argument("--slack", type=int, default=2)
    ap.add_argument("--min-ratio", type=float, default=0.6, help="an STT further from the reference casts no vote")
    ap.add_argument("--prosody", type=Path, default=None, help="roundtrip/prosody.py's file: <fast>/<slow>, <loud>/<soft>")
    ap.add_argument("--outside", type=Path, default=None, help="roundtrip/outside.py score's file")
    ap.add_argument("--outside-vote", default=None, help="the vote's name in it, e.g. pseudo+h0+g0")
    ap.add_argument("--outside-floor", type=float, default=0.2)
    ap.add_argument("--outside-kinds", default="laughs,breathes,coughs,sighs,cries,clears throat,sniffs,gasps",
                    help="the kinds an outside labeller writes")
    ap.add_argument("--rate-pct", type=float, default=5.0)
    ap.add_argument("--loud-db", type=float, default=6.0)
    a = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    from roundtrip.tags import tags

    hyp = [{}, {}]
    for n, files in enumerate((a.labels, a.second)):
        for p in files:
            for line in open(a.rt / "eval" / p):
                r = json.loads(line)
                hyp[n][r["id"]] = r["hyp"]
    meta = pq.read_table(a.rt / "meta.parquet")
    ids, refs = meta.column("id").to_pylist(), meta.column("tagged_text").to_pylist()

    # which kinds any two labellers agree on, over the rows all three labelled
    cells = {p: Counter() for p in combinations(range(3), 2)}
    rows = 0
    for i, ref in zip(ids, refs):
        if i not in hyp[0] or i not in hyp[1]:
            continue
        rows += 1
        has = [set(tags(ref)), set(tags(hyp[0][i])), set(tags(hyp[1][i]))]
        for x, y in cells:
            for k in has[x] | has[y]:
                cells[(x, y)][(k, "both" if k in has[x] and k in has[y] else "x" if k in has[x] else "y")] += 1
    kap = {}
    for (x, y), c in cells.items():
        for k in {k for k, _ in c}:
            b, ox, oy = c[(k, "both")], c[(k, "x")], c[(k, "y")]
            v = kappa(b, ox, oy, rows - b - ox - oy)
            kap.setdefault(k, {})[f"{NAMES[x]}~{NAMES[y]}"] = None if v is None else round(v, 4)
    kinds = {k for k, d in kap.items() if max((v for v in d.values() if v is not None), default=0) >= a.min_kappa}
    outside = {}
    if a.outside:
        outside = {k: v.get("mean_kappa") for k, v in json.loads(a.outside.read_text())["labellers"][a.outside_vote].items()}
        measured = set(a.outside_kinds.split(","))
        kinds = {k for k in kinds if (k not in outside and k not in measured) or (outside.get(k) or 0) >= a.outside_floor}

    whole = prosody_tags(a, meta) if a.prosody else {}
    new, before, after, by, voters_n = [], Counter(), Counter(), Counter(), Counter()
    for i, ref in zip(ids, refs):
        before.update(tags(ref))
        if i not in hyp[0] and i not in hyp[1]:
            new.append(None)
            continue
        text, who, n = vote_row(ref, [hyp[0].get(i), hyp[1].get(i)], kinds, a.slack, a.min_ratio)
        voters_n[n] += 1
        for k, ag in who:
            by[(k, "+".join(NAMES[v] for v in ag))] += 1
        if whole.get(i):
            w, p, sc = parse(text)
            text = render(w, p, sc + [(lab, 0, len(w) - 1) for lab in whole[i]]) if w else text
        new.append(text)
        after.update(tags(text))
    have = pa.array([t is not None for t in new])
    meta = meta.rename_columns([c if c != "tagged_text" else "tagged_text_v2" for c in meta.column_names])
    meta = meta.append_column("tagged_text", pa.array(new)).filter(have)
    a.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(meta, a.out / "meta.parquet")
    stats = {"rows": meta.num_rows, "without_labels": len(ids) - meta.num_rows, "rows_all_three_labelled": rows,
             "rows_by_voters": {str(k): v for k, v in sorted(voters_n.items())},
             "kinds": {k: {"kappa": kap.get(k, {}), "outside_kappa": outside.get(k), "voted_on": k in kinds,
                           "before": before[k], "after": after[k],
                           "kept_by": {w: n for (k2, w), n in sorted(by.items()) if k2 == k}}
                       for k in sorted(set(kap) | set(before), key=lambda k: -before[k])},
             "settings": {k: v for k, v in vars(a).items()
                          if k in ("min_kappa", "slack", "min_ratio", "rate_pct", "loud_db", "outside_vote",
                                   "outside_floor")}}
    (a.out / "vote.json").write_text(json.dumps(stats, indent=1))
    for k, v in stats["kinds"].items():
        if v["before"] or v["after"]:
            print(f"{k:14s} before {v['before']:7d} after {v['after']:7d} {'voted' if v['voted_on'] else 'dropped'} "
                  f"{v['kappa']} {v['kept_by']}")
    print("VOTE_DONE")


if __name__ == "__main__":
    main()
