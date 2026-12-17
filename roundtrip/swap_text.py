#!/usr/bin/env python3
"""A round folder whose rows keep their audio and speech tokens but take another folder's text. CPU.

    python -m roundtrip.swap_text --rt $MELATI_DATA/roundtrip6 --text $MELATI_DATA/yv4c/rt --out $MELATI_DATA/roundtrip8

So a TTS can be trained on the label rule a tag-writing Whisper was trained on (here the fourth version's: the
`agreed` sounds, the release's four confirmed kinds, the vote), and judged by that Whisper on the same terms. A row
takes --text's `tagged_text` where --text holds its id (that text was written on the same cut of the row: see
roundtrip/retext.py), else keeps its own; the old text stays as `tagged_text_before`. pcm/ and codes/ are linked,
speakers.json and every roundtrip*.jsonl and inserted*.jsonl are copied, and each roundtrip*.jsonl is also written
with the new text as <name>_swapped.jsonl (same rows, same voices). Writes <out>/swap.json: rows changed and, per
split and kind, the tags before and after. Counts only.
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from roundtrip.tags import tags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = pq.read_table(a.text / "meta.parquet", columns=["id", "tagged_text"])
    new = dict(zip(t.column("id").to_pylist(), t.column("tagged_text").to_pylist()))
    src = pq.read_table(a.rt / "meta.parquet")
    ids, old, split = (src.column(c).to_pylist() for c in ("id", "tagged_text", "split"))
    text = [new.get(i, o) for i, o in zip(ids, old)]
    before, after, changed, found = {}, {}, Counter(), Counter()
    for i, o, n, s in zip(ids, old, text, split):
        found[s] += i in new
        changed[s] += n != o
        before.setdefault(s, Counter()).update(tags(o))
        after.setdefault(s, Counter()).update(tags(n))
    a.out.mkdir(parents=True, exist_ok=True)
    cols = {c: src.column(c) for c in src.schema.names if c not in ("tagged_text", "tagged_text_before")}
    cols["tagged_text_before"] = pa.array(old)
    cols["tagged_text"] = pa.array(text)
    pq.write_table(pa.table(cols), a.out / "meta.parquet")
    for d in ("pcm", "codes"):
        link = a.out / d
        if not link.exists():
            link.symlink_to((a.rt / d).resolve())
    for f in a.rt.glob("*.jsonl"):
        if f.name.startswith(("roundtrip", "inserted")):
            shutil.copy(f, a.out / f.name)
    if (a.rt / "speakers.json").exists():
        shutil.copy(a.rt / "speakers.json", a.out / "speakers.json")
    swapped = {}
    for f in sorted(a.rt.glob("roundtrip*.jsonl")):
        rows = [json.loads(x) for x in open(f)]
        n = 0
        with open(a.out / f"{f.stem}_swapped.jsonl", "w") as fh:
            for r in rows:
                if r["id"] in new:
                    n += new[r["id"]] != r["tagged_text"]
                    r = dict(r, tagged_text=new[r["id"]])
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        swapped[f.stem] = {"rows": len(rows), "changed": n}
    kinds = sorted(set().union(*before.values(), *after.values()))
    out = {"rt": a.rt.name, "text": str(a.text.relative_to(a.text.parent.parent)), "rows": len(ids),
           "by_split": {s: {"rows": split.count(s), "with_new_text": found[s], "changed": changed[s],
                            "tags": {k: {"before": before[s][k], "after": after[s][k]} for k in kinds
                                     if before[s][k] or after[s][k]}} for s in sorted(set(split))},
           "row_sets": swapped}
    (a.out / "swap.json").write_text(json.dumps(out, indent=1) + "\n")
    for s, v in out["by_split"].items():
        print(s, v["rows"], "new text", v["with_new_text"], "changed", v["changed"])
        for k in ("laughs", "breathes", "coughs", "sighs", "gasps", "cries", "pause", "happy"):
            if k in v["tags"]:
                print(f"   {k:10s} {v['tags'][k]['before']:8,} -> {v['tags'][k]['after']:8,}")
    print("row sets", swapped)
    print("SWAP_DONE")


if __name__ == "__main__":
    main()
