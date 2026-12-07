#!/usr/bin/env python3
"""An Emilia-NV run folder as a folder the round trip can read. CPU.

    python scripts/emilia_nv_rt.py meta --run $MELATI_DATA/emilia_nv/part_a --name nva
    python -m roundtrip.pcm --hf $RUN/hfl --out $RUN/rt/pcm
    python -m roundtrip.candidates --work $RUN/work --rt $RUN/rt --hf $RUN/hfl --config roundtrip/candidates.json --out $RUN/rt2
    python scripts/emilia_nv_rt.py select --run $MELATI_DATA/emilia_nv/part_a

`meta` links the run's packed shards as <run>/hfl/data/train-<name>-NNNNN.parquet (every source names its shards
train-NNNNN, and roundtrip/join.py wants no two files of one name) and writes <run>/rt/meta.parquet: every row a
train row. `select`, after roundtrip/candidates.py, marks the rows a recogniser should label (`split` = label: a
candidate tag of a kind outside --common) and writes <run>/rt2/outside.jsonl, NVSpeech's kinds for each clip in
Melati's names, for roundtrip/confirm.py.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roundtrip.tags import tags  # noqa: E402

COLS = ["id", "recording", "speaker", "duration", "language", "tagged_text", "mos", "align_score", "squeezed_words"]
NV = {"Laughter": "laughs", "Breathing": "breathes", "Cough": "coughs", "Sigh": "sighs", "Crying": "cries"}
NV_TAG = re.compile(r"\[([A-Za-z]+(?:-[a-z]+)?)\]")


def meta(a):
    (a.run / "hfl" / "data").mkdir(parents=True, exist_ok=True)
    parts = []
    for p in sorted((a.run / "hf" / "data").glob("train-*.parquet")):
        link = a.run / "hfl" / "data" / p.name.replace("train-", f"train-{a.name}-")
        if not link.exists():
            link.symlink_to(p)
        parts.append(pq.read_table(p, columns=COLS))
    t = pa.concat_tables(parts)
    t = t.append_column("split", pa.array(["train"] * t.num_rows))
    (a.run / "rt").mkdir(exist_ok=True)
    pq.write_table(t, a.run / "rt" / "meta.parquet")
    print(f"{t.num_rows} rows, {sum(t.column('duration').to_pylist()) / 3600:.1f} h")
    print("NV_META_DONE")


def select(a):
    common = set(a.common.split(","))
    p = a.run / "rt2" / "meta.parquet"
    t = pq.read_table(p)
    kinds = [set(tags(x)) for x in t.column("tagged_text").to_pylist()]
    split = ["label" if k - common else "train" for k in kinds]
    pq.write_table(t.set_column(t.column_names.index("split"), "split", pa.array(split)), p)
    n = Counter()
    with open(a.run / "rt2" / "outside.jsonl", "w") as f:
        for line in open(a.run / "nv_text.jsonl"):
            r = json.loads(line)
            ks = sorted({NV[x] for x in NV_TAG.findall(r["nv_text"] or "") if x in NV})
            n.update(ks)
            f.write(json.dumps({"recording": r["id"], "kinds": ks}) + "\n")
    dur = t.column("duration").to_pylist()
    print(json.dumps({"rows": t.num_rows, "to_label": split.count("label"),
                      "hours_to_label": round(sum(d for d, s in zip(dur, split) if s == "label") / 3600, 1),
                      "outside_clips_by_kind": dict(n)}))
    print("NV_SELECT_DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("meta")
    m.add_argument("--run", type=Path, required=True)
    m.add_argument("--name", required=True)
    s = sub.add_parser("select")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--common", default="breathes,laughs,happy,angry,fast,slow")
    a = ap.parse_args()
    {"meta": meta, "select": select}[a.cmd](a)


if __name__ == "__main__":
    main()
