#!/usr/bin/env python3
"""The round-trip rows again, each spoken by a voice that carries its tag in training. CPU.

    python -m roundtrip.voices --rt $MELATI_DATA/roundtrip4 --out roundtrip_voiced.jsonl

roundtrip/split.py picks the 16 train speakers with the most clean speech, and roundtrip/by_voice.py shows that such
voices seldom laugh, and are seldom tagged happy or angry, in training. This writes the same rows with, for each tagged
row, a voice drawn from the train speakers who hold the row's rarest kind most often: --per-kind speakers of
--min-rows rows or more and a median SOTA-MOS of --min-mos or more, who wear the kind on at most --max-rate of their
rows (so within the voice the tag still tells rows apart). An untagged row keeps its voice. The same file spoken with
--plain is the control: what the voice does with no tag asked.
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from roundtrip.tags import tags

ap = argparse.ArgumentParser()
ap.add_argument("--rt", type=Path, required=True)
ap.add_argument("--rows", default="roundtrip.jsonl")
ap.add_argument("--out", default="roundtrip_voiced.jsonl")
ap.add_argument("--per-kind", type=int, default=8)
ap.add_argument("--min-rows", type=int, default=200)
ap.add_argument("--min-mos", type=float, default=3.0)
ap.add_argument("--max-rate", type=float, default=0.6)
args = ap.parse_args()
import pyarrow.parquet as pq  # noqa: E402

t = pq.read_table(args.rt / "meta.parquet", columns=["speaker", "split", "tagged_text", "mos"]).to_pydict()
n, has, mos, total = Counter(), defaultdict(Counter), defaultdict(list), Counter()
for spk, split, text, m in zip(t["speaker"], t["split"], t["tagged_text"], t["mos"]):
    if split != "train":
        continue
    n[spk] += 1
    if m is not None:
        mos[spk].append(m)
    for k in set(tags(text or "")):
        has[k][spk] += 1; total[k] += 1
ok = {s for s in n if n[s] >= args.min_rows and mos[s] and statistics.median(mos[s]) >= args.min_mos}
pool = {k: [s for s, c in has[k].most_common() if s in ok and c / n[s] <= args.max_rate][:args.per_kind] for k in has}
used, stats = Counter(), {}
with open(args.rt / args.out, "w") as f:
    for line in open(args.rt / args.rows):
        r = json.loads(line)
        kinds = [k for k in tags(r["tagged_text"]) if pool.get(k)]
        if kinds:
            k = min(kinds, key=lambda k: total[k])
            r["voice"] = pool[k][used[k] % len(pool[k])]
            r["voice_kind"] = k
            used[k] += 1
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
for k, v in sorted(pool.items(), key=lambda x: -total[x[0]]):
    stats[k] = {"rows_given_its_voices": used[k], "train_row_rate": round(total[k] / sum(n.values()), 4),
                "voices": [{"train_rows": n[s], "rate": round(has[k][s] / n[s], 3),
                            "mos": round(statistics.median(mos[s]), 2)} for s in v]}
    print(f"{k:14s} rows {used[k]:4d}  voices' own rate " + " ".join(f"{x['rate']:.2f}" for x in stats[k]["voices"]))
(args.rt / (Path(args.out).stem + ".json")).write_text(json.dumps(stats, indent=1))
print("VOICES_DONE")
