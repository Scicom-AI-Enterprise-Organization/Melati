#!/usr/bin/env python3
"""The next round's tags: the pseudo-labels the held-out STT heard too, plus what it heard that they missed. CPU.

    python -m roundtrip.merge --rt $MELATI_DATA/roundtrip2 --labels h0/fold_0of2.jsonl --labels h1/fold_1of2.jsonl \
        --test-labels h0/test.jsonl --out $MELATI_DATA/roundtrip3

Each train row was transcribed by a Whisper that never saw its recording (stt_train --hold-out). Its tags are mapped
onto the row's own words (the reference transcript stays; only the tags move), and a tag is kept:
- where the pseudo-labeller and the STT agree: the same kind at the same place (a point tag within --slack word
  boundaries, a scope overlapping the other's words);
- where only the STT wrote it, for a kind whose held-out precision against the pseudo-labels is --add-precision or
  more (the STT found a sound the labeller missed);
and only for a kind the held-out STT recalls at --min-recall or more: a kind no model trained on half the data can
hear in the other half is not consistent with its audio, and is dropped. Test rows are labelled the same way, by a
held-out model, so the next round is scored against tags made like its training tags.
"""
import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path

TOKEN = re.compile(r"\[[a-z][a-z ]*[a-z]\]|</?[a-z]+>|[^\s\[<]+")


def parse(text):
    """-> (words, points [(slot, kind)], scopes [(label, first, last)]). A point tag's slot is the number of words
    before it; a scope covers words first..last."""
    words, points, scopes, open_ = [], [], [], {}
    for t in TOKEN.findall(text):
        if t.startswith("["):
            points.append((len(words), t[1:-1]))
        elif t.startswith("</"):
            lab = t[2:-1]
            if lab in open_:
                a = open_.pop(lab)
                if len(words) > a:
                    scopes.append((lab, a, len(words) - 1))
        elif t.startswith("<") and t.endswith(">"):
            open_[t[1:-1]] = len(words)
        else:
            words.append(t)
    return words, points, scopes


def render(words, points, scopes):
    """The inverse of parse. Scopes are written outermost first where they start together; a scope that would cross
    another is cut to fit inside it (as melati.tags.render does)."""
    scopes = sorted(scopes, key=lambda s: (s[1], -s[2]))
    kept = []
    for lab, a, b in scopes:
        for _, a2, b2 in kept:
            if a2 <= a <= b2 < b:
                b = b2
            elif a < a2 <= b < b2:
                b = a2 - 1
        if a <= b and not any(lab == k[0] and a <= k[2] and k[1] <= b for k in kept):
            kept.append((lab, a, b))
    out = []
    for i in range(len(words) + 1):
        out += [f"</{lab}>" for lab, a, b in sorted(kept, key=lambda s: -s[1]) if b + 1 == i]
        out += [f"[{k}]" for s, k in points if s == i]
        out += [f"<{lab}>" for lab, a, b in sorted(kept, key=lambda s: (s[1], -s[2])) if a == i]
        if i < len(words):
            out.append(words[i])
    text = " ".join(out)
    text = re.sub(r"<([a-z]+)> ", r"<\1>", text)
    return re.sub(r" </([a-z]+)>", r"</\1>", text)


def norm(w):
    return re.sub(r"[^\w]", "", w.lower())


def slot_map(ref_words, hyp_words):
    """hyp word boundary -> ref word boundary, through the words both hold (difflib on normalised words)."""
    sm = difflib.SequenceMatcher(None, [norm(w) for w in hyp_words], [norm(w) for w in ref_words], autojunk=False)
    m = [None] * (len(hyp_words) + 1)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n + 1):
            m[a + k] = b + k
    m[0] = 0 if m[0] is None else m[0]
    m[-1] = len(ref_words) if m[-1] is None else m[-1]
    last = 0
    for i in range(len(m)):                 # an unmatched boundary takes the last matched one before it
        if m[i] is None:
            m[i] = last
        last = m[i]
    return m, sm.ratio()


def merge_row(ref, hyp, keep_kinds, add_kinds, slack):
    rw, rp, rs = parse(ref)
    hw, hp, hs = parse(hyp)
    m, ratio = slot_map(rw, hw)
    hp = [(m[s], k) for s, k in hp]
    hs = [(lab, m[a], max(m[a], m[b + 1] - 1)) for lab, a, b in hs]
    points, used = [], set()
    for s, k in rp:
        if k not in keep_kinds:
            continue
        j = next((j for j, (s2, k2) in enumerate(hp) if j not in used and k2 == k and abs(s2 - s) <= slack), None)
        if j is not None:
            used.add(j); points.append((s, k))
    points += [(s, k) for j, (s, k) in enumerate(hp) if j not in used and k in add_kinds]
    scopes, used = [], set()
    for lab, a, b in rs:
        if lab not in keep_kinds:
            continue
        j = next((j for j, (l2, a2, b2) in enumerate(hs) if j not in used and l2 == lab and a2 <= b and a <= b2), None)
        if j is not None:
            used.add(j); scopes.append((lab, a, b))
    scopes += [(lab, a, b) for j, (lab, a, b) in enumerate(hs) if j not in used and lab in add_kinds and a <= b]
    return render(rw, sorted(points), scopes), ratio


def prosody_tags(a, meta):
    """{row id: [labels]}: <fast>/<slow> for the --rate-pct fastest and slowest rows of each language (2 s of speech
    or more), <loud>/<soft> for a row --loud-db over or under its speaker's median level (speakers with 10 rows or
    more; never <soft> on a whispered row, which is soft already)."""
    import numpy as np
    import pyarrow.parquet as pq

    pr = {r["id"]: r for r in pq.read_table(a.prosody).to_pylist()}
    info = {i: (lang, spk, txt) for i, lang, spk, txt in zip(meta.column("id").to_pylist(), meta.column("language").to_pylist(),
                                                           meta.column("speaker").to_pylist(),
                                                           meta.column("tagged_text").to_pylist())}
    by_lang, by_spk = {}, {}
    for i, (lang, spk, _) in info.items():
        r = pr.get(i)
        if r and r["syl_rate"] and r["speech_s"] >= 2.0:
            by_lang.setdefault(lang, []).append(r["syl_rate"])
        if r and r["loud_db"] is not None:
            by_spk.setdefault(spk, []).append(r["loud_db"])
    lo = {k: np.percentile(v, a.rate_pct) for k, v in by_lang.items() if len(v) >= 1000}
    hi = {k: np.percentile(v, 100 - a.rate_pct) for k, v in by_lang.items() if len(v) >= 1000}
    med = {k: float(np.median(v)) for k, v in by_spk.items() if len(v) >= 10}
    out = {}
    for i, (lang, spk, txt) in info.items():
        r, labs = pr.get(i), []
        if not r:
            continue
        if r["syl_rate"] and r["speech_s"] >= 2.0 and lang in hi:
            labs += ["fast"] if r["syl_rate"] >= hi[lang] else ["slow"] if r["syl_rate"] <= lo[lang] else []
        if r["loud_db"] is not None and spk in med:
            d = r["loud_db"] - med[spk]
            labs += ["loud"] if d >= a.loud_db else ["soft"] if d <= -a.loud_db and "<whisper>" not in txt else []
        if labs:
            out[i] = labs
    return out


def agreement_by_conf(meta, hyps):
    """Per kind, how often the held-out STT writes the kind in a row whose pseudo-labels hold it, by the labeller's
    confidence (its highest for the kind in the row), in five bins of equal count: the evidence for each kind's
    threshold, with no human label."""
    import numpy as np

    from roundtrip.tags import tags

    seen = {}
    for i, conf in zip(meta.column("id").to_pylist(), meta.column("tag_conf").to_pylist()):
        if i not in hyps or not conf:
            continue
        best = {}
        for k, c in json.loads(conf):
            if c is not None:
                best[k] = max(best.get(k, 0.0), c)
        h = tags(hyps[i])
        for k, c in best.items():
            seen.setdefault(k, []).append((c, bool(h[k])))
    out = {}
    for k, v in seen.items():
        if len(v) < 100:
            continue
        v.sort()
        out[k] = []
        for part in np.array_split(np.arange(len(v)), 5):
            cs = [v[j][0] for j in part]
            out[k].append({"conf": [round(cs[0], 3), round(cs[-1], 3)], "rows": len(part),
                           "heard": round(sum(v[j][1] for j in part) / len(part), 3)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--labels", action="append", required=True, help="eval/<name>/fold_*.jsonl, under --rt")
    ap.add_argument("--test-labels", required=True, help="eval/<name>/<source>.jsonl of the test rows")
    ap.add_argument("--scores", action="append", required=True, help="eval/<name>/score.json of each fold (its "
                    "`fold:` sources, or `split:train` where the STT never trained on the source at all)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-recall", type=float, default=0.15)
    ap.add_argument("--add-precision", type=float, default=0.7)
    ap.add_argument("--slack", type=int, default=2)
    ap.add_argument("--min-ratio", type=float, default=0.6, help="a transcript further from the reference keeps no tag")
    ap.add_argument("--prosody", type=Path, default=None, help="roundtrip/prosody.py's file: <fast>/<slow>, <loud>/<soft>")
    ap.add_argument("--rate-pct", type=float, default=5.0, help="fast and slow: this share of each language's rows")
    ap.add_argument("--loud-db", type=float, default=6.0, help="loud and soft: this far from the speaker's median")
    a = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    from roundtrip.tags import tags

    # each kind's held-out recall and precision, both folds pooled
    tot = Counter()
    for p in a.scores:
        for src, v in json.load(open(a.rt / "eval" / p)).items():
            if src.startswith(("fold:", "split:train")):
                for k, d in v["per_kind"].items():
                    tot[(k, "ref")] += d["ref"]; tot[(k, "hyp")] += d["hyp"]; tot[(k, "both")] += d["both"]
    kinds = {k for k, _ in tot}
    rec = {k: tot[(k, "both")] / tot[(k, "ref")] if tot[(k, "ref")] else 0.0 for k in kinds}
    prec = {k: tot[(k, "both")] / tot[(k, "hyp")] if tot[(k, "hyp")] else 0.0 for k in kinds}
    keep = {k for k in kinds if rec[k] >= a.min_recall}
    add = {k for k in keep if prec[k] >= a.add_precision}

    hyps = {}
    for p in a.labels + [a.test_labels]:
        for line in open(a.rt / "eval" / p):
            r = json.loads(line)
            hyps[r["id"]] = r["hyp"]
    meta = pq.read_table(a.rt / "meta.parquet")
    ids, refs = meta.column("id").to_pylist(), meta.column("tagged_text").to_pylist()
    whole = prosody_tags(a, meta) if a.prosody else {}
    conf_by = agreement_by_conf(meta, hyps)
    new, before, after, far = [], Counter(), Counter(), 0
    for i, ref in zip(ids, refs):
        before.update(tags(ref))
        if i not in hyps:
            new.append(None)
            continue
        text, ratio = merge_row(ref, hyps[i], keep, add, a.slack)
        if ratio < a.min_ratio:
            text, far = merge_row(ref, "", set(), set(), a.slack)[0], far + 1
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
    stats = {"rows": meta.num_rows, "without_labels": len(ids) - meta.num_rows, "far_from_reference": far,
             "kinds": {k: {"heldout_recall": round(rec[k], 3), "heldout_precision": round(prec[k], 3),
                           "kept": k in keep, "added_where_heard": k in add, "before": before[k], "after": after[k]}
                       for k in sorted(kinds, key=lambda k: -before[k])},
             "agreement_by_confidence": conf_by,
             "settings": {k: v for k, v in vars(a).items()
                          if k in ("min_recall", "add_precision", "slack", "min_ratio", "rate_pct", "loud_db")}}
    (a.out / "merge.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print("MERGE_DONE")


if __name__ == "__main__":
    main()
