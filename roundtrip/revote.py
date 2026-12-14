#!/usr/bin/env python3
"""A row's sounds voted on again by three labellers, one of which cannot place its tags. CPU.

    python -m roundtrip.revote --rt $MELATI_DATA/yv3/rt --stt c0/fold_0of2c.jsonl --stt c1/fold_1of2c.jsonl \\
        --stt c0/split_test.jsonl --rows nvasr/split_train.jsonl --rows nvasr/split_test.jsonl --out $MELATI_DATA/yv4/rt

The labellers of a row are its own tags, a tag-writing Whisper that never trained on its recording (--stt, files under
<rt>/eval/, the first file naming a row wins) and a recogniser from outside the pipeline whose words are not the
row's words (--rows: it names the kinds it heard in the row, not where). For the kinds all three write (KINDS):

    a tag of the row stays     where the Whisper wrote the same kind within --slack words, or the outside
                               recogniser heard the kind in the row
    a tag is added             where the Whisper wrote a kind the row lacks there and the outside recogniser heard
                               the kind in the row; it goes where the Whisper put it

So every kept tag has two of the three behind it. A Whisper whose transcript is further than --min-ratio from the
row's words casts no vote in that row; a row no Whisper or no outside recogniser labelled keeps its tags. Every
other tag of the row is left as it is, and so is a row's tag of a kind named with --keep (that kind is only added
to). Writes <out>/meta.parquet (tagged_text, the old one as tagged_text_before),
links <out>/pcm to the source's, and <out>/revote.json: per kind the tags before and after and who stood behind them.
"""
import argparse
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from roundtrip.retext import norm, render, tokens, word_map
from roundtrip.tags import tags

KINDS = ("laughs", "breathes", "coughs", "sighs")


def points(toks, kinds):
    """[(place, kind, token index)] of the point tags of `kinds`: place = the number of words before the tag."""
    out, n = [], 0
    for i, (t, v) in enumerate(toks):
        if t == "w":
            n += 1
        elif t == "p" and v in kinds:
            out.append((n, v, i))
    return out


def revote(ref: str, hyp, heard, kinds=KINDS, slack=2, min_ratio=0.6, keep=()):
    """-> (text, who): `ref` with its tags of `kinds` voted on; `hyp` a Whisper's tagged text or None, `heard` the
    kinds the outside recogniser wrote in the row or None. who counts (kind, voters) of kept and dropped tags.
    A kind in `keep` is only added to: the row's own tags of it stay whoever else has them."""
    who = Counter()
    if hyp is None and heard is None:
        return ref, who
    rt = tokens(ref)
    rw = [v for t, v in rt if t == "w"]
    hp = None
    if hyp is not None:
        ht = tokens(hyp)
        hw = [v for t, v in ht if t == "w"]
        a, b = [norm(w) for w in hw], [norm(w) for w in rw]
        if rw and hw and SequenceMatcher(None, a, b, autojunk=False).ratio() >= min_ratio:
            m = word_map(hw, rw)
            hp = [[m[n], k, False] for n, k, _ in points(ht, kinds)]
    if hp is None and heard is None:
        return ref, who
    drop = set()
    for place, k, i in points(rt, kinds):
        match = None
        if hp is not None:
            match = next((x for x in hp if not x[2] and x[1] == k and abs(x[0] - place) <= slack), None)
            if match is not None:
                match[2] = True
        nv = heard is not None and k in heard
        if match is not None or nv:
            who[(k, "row+stt+outside" if match is not None and nv else "row+stt" if match is not None else "row+outside")] += 1
        elif k in keep:
            who[(k, "row alone, kept")] += 1
        elif hp is not None and heard is not None:
            drop.add(i)                                  # both others looked and neither has it
            who[(k, "dropped")] += 1
        else:
            who[(k, "row, one voter absent")] += 1
    add = [(place, k) for place, k, used in (hp or []) if not used and heard is not None and k in heard]
    for _, k in add:
        who[(k, "stt+outside")] += 1
    if not drop and not add:
        return ref, who
    add.sort()
    out = [("p", k) for j, k in add if j == 0]
    n = 0
    for i, (t, v) in enumerate(rt):
        if i in drop:
            continue
        out.append((t, v))
        if t == "w":
            n += 1
            out += [("p", k) for j, k in add if j == n]
    return render(out), who


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--stt", action="append", required=True, help="<rt>/eval/<this>: {id, hyp} a line; repeat")
    ap.add_argument("--rows", action="append", required=True, help="<rt>/eval/<this> of the outside recogniser; repeat")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--slack", type=int, default=2)
    ap.add_argument("--min-ratio", type=float, default=0.6)
    ap.add_argument("--keep", action="append", default=[], choices=KINDS,
                    help="a kind whose tags are added but never dropped; repeat")
    a = ap.parse_args()
    hyp, heard = {}, {}
    for f in a.stt:
        for line in open(a.rt / "eval" / f):
            r = json.loads(line)
            hyp.setdefault(r["id"], r["hyp"])
    for f in a.rows:
        for line in open(a.rt / "eval" / f):
            r = json.loads(line)
            heard[r["id"]] = {k for k, n in tags(r["hyp"]).items() if n and k in KINDS}
    meta = pq.read_table(a.rt / "meta.parquet")
    rows = meta.to_pylist()
    who, before, after, n = Counter(), Counter(), Counter(), Counter()
    by_set = {}
    for r in rows:
        old = r["tagged_text"]
        new, w = revote(old, hyp.get(r["id"]), heard.get(r["id"]), KINDS, a.slack, a.min_ratio, tuple(a.keep))
        who.update(w)
        n["rows"] += 1; n["changed"] += new != old
        n["with_stt"] += r["id"] in hyp; n["with_outside"] += r["id"] in heard
        tb, ta = tags(old), tags(new)
        s = by_set.setdefault(f"{r.get('set', '?')}:{r['split']}", {"before": Counter(), "after": Counter()})
        for k in KINDS:
            before[k] += tb.get(k, 0); after[k] += ta.get(k, 0)
            s["before"][k] += tb.get(k, 0); s["after"][k] += ta.get(k, 0)
        r["tagged_text_before"] = old
        r["tagged_text"] = new
        r.pop("timed_text", None)                        # made for the old text (roundtrip/timed.py: run it again)
    a.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), a.out / "meta.parquet")
    if not (a.out / "pcm").exists():
        (a.out / "pcm").symlink_to((a.rt / "pcm").resolve())
    rep = {"kinds": list(KINDS), **n, "settings": {"slack": a.slack, "min_ratio": a.min_ratio, "keep": a.keep},
           "tags": {k: {"before": before[k], "after": after[k],
                        "by": {w_: c for (k2, w_), c in sorted(who.items()) if k2 == k}} for k in KINDS},
           "by_set": {s: {"before": dict(v["before"]), "after": dict(v["after"])} for s, v in sorted(by_set.items())}}
    (a.out / "revote.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("rows", "changed", "with_stt", "with_outside", "tags")}))


if __name__ == "__main__":
    main()
