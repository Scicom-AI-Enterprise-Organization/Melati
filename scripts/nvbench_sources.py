#!/usr/bin/env python3
"""CharlesNi/NV-Bench's reference recordings as Melati source recordings, with their tagged text kept as the answer
key. CPU.

    python scripts/nvbench_sources.py --repo-dir <snapshot of CharlesNi/NV-Bench> --out $MELATI_DATA/nvbench

NV-Bench (CC BY-NC-SA 4.0) is 1,651 in-the-wild utterances in Chinese and English, each with a transcript carrying
inline nonverbal tags ([Laughter], [Cough], [Sigh], [Breathing], interjections such as [Surprise-oh]) checked by
people. Its target text is the text of its reference recording, so the recordings, run through the pipeline, measure
Melati's taggers against human labels Melati never trained on. Writes <out>/clips/<subset>/<n>.mp3,
<out>/sources.jsonl (id, path, bytes) and <out>/truth.jsonl (id, subset, category, text).
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--repo-dir", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
n = 0
with open(a.out / "sources.jsonl", "w") as src, open(a.out / "truth.jsonl", "w") as truth:
    for p in sorted((a.repo_dir / "data").glob("*/test.parquet")):
        subset = p.parent.name
        d = a.out / "clips" / subset
        d.mkdir(parents=True, exist_ok=True)
        t = pq.read_table(p, columns=["text", "category", "wav"]).to_pylist()
        for k, r in enumerate(t):
            data = r["wav"]["bytes"]
            f = d / f"{k:05d}.mp3"
            f.write_bytes(data)
            rid = f"nvb_{subset}_{k:05d}"
            src.write(json.dumps({"id": rid, "path": str(f), "bytes": len(data)}) + "\n")
            truth.write(json.dumps({"id": rid, "subset": subset, "category": r["category"], "text": r["text"]},
                                   ensure_ascii=False) + "\n")
            n += 1
        print(f"{subset}: {len(t)}", flush=True)
print(f"{n} recordings -> {a.out}")
print("NVBENCH_SOURCES_DONE")
