#!/usr/bin/env python3
"""Several sources' round folders as one: their rows, their 16 kHz audio and their speech tokens. CPU.

    python -m roundtrip.join --rt $MELATI_DATA/roundtrip3 --rt $MELATI_DATA/expr/all/rt3 --out $MELATI_DATA/roundtrip5

Each --rt is a folder a round can train from (meta.parquet with `split` and `tagged_text`, pcm/, codes/), made from
its own packed dataset. Writes <out>/meta.parquet (the columns every folder holds, and `source`, the folder's place
in the list), links every pcm/ and codes/ file into <out> (it stops if two sources hold a file of the same name), and
copies the first folder's speakers.json. Row ids must not repeat across folders. Writes <out>/join.json: rows, hours and tags by source and split.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from roundtrip.tags import tags

ap = argparse.ArgumentParser()
ap.add_argument("--rt", type=Path, action="append", required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

tables = [pq.read_table(rt / "meta.parquet") for rt in args.rt]
cols = [c for c in tables[0].column_names if all(c in t.column_names for t in tables)]
parts = []
for n, t in enumerate(tables):
    t = t.select(cols)
    parts.append(t.append_column("source", pa.array([n] * t.num_rows, type=pa.int8())))
meta = pa.concat_tables(parts, promote_options="default")
ids = meta.column("id").to_pylist()
assert len(set(ids)) == len(ids), "a row id is in two sources"
args.out.mkdir(parents=True, exist_ok=True)
pq.write_table(meta, args.out / "meta.parquet")

for sub in ("pcm", "codes"):
    (args.out / sub).mkdir(exist_ok=True)
    for rt in args.rt:
        for f in sorted((rt / sub).iterdir()):
            dst = args.out / sub / f.name
            if dst.is_symlink() and dst.resolve() == f.resolve():
                continue
            assert not dst.exists() and not dst.is_symlink(), f"two sources hold {sub}/{f.name}"
            dst.symlink_to(f.resolve())
(args.out / "speakers.json").write_text((args.rt[0] / "speakers.json").read_text())

stats = {}
for n, rt in enumerate(args.rt):
    t = parts[n]
    by = {}
    for split, dur, text in zip(t.column("split").to_pylist(), t.column("duration").to_pylist(),
                                t.column("tagged_text").to_pylist()):
        b = by.setdefault(split, {"rows": 0, "hours": 0.0, "tags": Counter()})
        b["rows"] += 1; b["hours"] += dur / 3600; b["tags"].update(tags(text or ""))
    stats[str(n)] = {"folder": rt.name, **{s: {"rows": b["rows"], "hours": round(b["hours"], 1),
                                               "tags": dict(b["tags"].most_common())} for s, b in by.items()}}
(args.out / "join.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
print("JOIN_DONE")
