#!/usr/bin/env python3
"""Train and test splits for the round trip, by recording, with every tag kind in the test split.

    python -m roundtrip.split --hf $MELATI_DATA/pack/hf --out $MELATI_DATA/roundtrip

Writes into --out: meta.parquet (every segment row without its audio, with `split`), roundtrip.jsonl (the test rows
the TTS speaks: up to --per-kind rows holding each tag kind and as many with no tag), speakers.json (the train
speakers the TTS speaks them with) and split.json (aggregate counts, for results/).

A recording is in one split only, so no speaker is in both. Rare kinds decide first: the recordings holding a kind
are taken in turn (most first), every second one to test, until test holds --rare-share of that kind. Random
recordings then fill test to --test-share of the hours.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from roundtrip.tags import KINDS, tags

COLS = ["id", "recording", "speaker", "duration", "language", "tagged_text", "mos", "align_score", "squeezed_words"]
RARE = ["whisper", "clears throat", "coughs", "sniffs", "sad"]      # under 1,500 tags in the whole set

ap = argparse.ArgumentParser()
ap.add_argument("--hf", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--test-share", type=float, default=0.01, help="of the hours")
ap.add_argument("--rare-share", type=float, default=0.25, help="of each rare kind's tags")
ap.add_argument("--per-kind", type=int, default=200)
ap.add_argument("--min-s", type=float, default=2.0)
ap.add_argument("--max-s", type=float, default=20.0)
ap.add_argument("--speakers", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--by-language", action="store_true",
                help="--per-kind rows of each kind in each language, each spoken by --speakers voices of its language")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
rng = random.Random(args.seed)

table = pa.concat_tables(pq.read_table(p, columns=COLS) for p in sorted((args.hf / "data").glob("train-*.parquet")))
rows = table.to_pylist()
per_rec, hours = defaultdict(Counter), Counter()
for r in rows:
    r["tags"] = tags(r["tagged_text"])
    per_rec[r["recording"]].update(r["tags"])
    hours[r["recording"]] += r["duration"] / 3600
total = Counter()
for c in per_rec.values():
    total.update(c)

test = set()
for kind in RARE:
    have = sorted((rec for rec in per_rec if per_rec[rec][kind]), key=lambda rec: (-per_rec[rec][kind], rec))
    held = sum(per_rec[rec][kind] for rec in test)
    for i, rec in enumerate(have):
        if held >= args.rare_share * total[kind]:
            break
        if i % 2 == 0 and rec not in test:
            test.add(rec); held += per_rec[rec][kind]
rest = sorted(set(per_rec) - test)
rng.shuffle(rest)
goal = args.test_share * sum(hours.values())
for rec in rest:
    if sum(hours[r] for r in test) >= goal:
        break
    test.add(rec)

for r in rows:
    r["split"] = "test" if r["recording"] in test else "train"
pq.write_table(pa.Table.from_pylist([{k: v for k, v in r.items() if k != "tags"} for r in rows]),
               args.out / "meta.parquet")

# the rows the TTS speaks: test rows of a speakable length, by kind, and as many with no tag
ok = [r for r in rows if r["split"] == "test" and args.min_s <= r["duration"] <= args.max_s and not r["squeezed_words"]]
rng.shuffle(ok)
langs = sorted({r["language"] for r in ok}) if args.by_language else [None]
chosen, seen = [], set()
for lang in langs:
    mine = [r for r in ok if lang is None or r["language"] == lang]
    for kind in KINDS:
        for r in [r for r in mine if r["tags"][kind]][:args.per_kind]:
            if r["id"] not in seen:
                seen.add(r["id"]); chosen.append(r)
    for r in [r for r in mine if not r["tags"]][:args.per_kind]:
        seen.add(r["id"]); chosen.append(r)

# the voices: the train speakers with the most clean speech (of the row's own language, with --by-language)
spk = defaultdict(Counter)
for r in rows:
    if r["split"] == "train" and (r["mos"] or 0) >= 3.5 and not r["tags"]["whisper"]:
        spk[r["language"] if args.by_language else None][r["speaker"]] += r["duration"]
speakers = {lang: [s for s, _ in spk[lang].most_common(args.speakers)] for lang in spk}
with open(args.out / "roundtrip.jsonl", "w") as f:
    for i, r in enumerate(chosen):
        mine = speakers[r["language"] if args.by_language else None]
        f.write(json.dumps({"id": r["id"], "tagged_text": r["tagged_text"], "language": r["language"],
                            "duration": r["duration"], "voice": mine[i % len(mine)]}, ensure_ascii=False) + "\n")
json.dump(speakers if args.by_language else speakers[None], open(args.out / "speakers.json", "w"), indent=1)


def summary(split):
    sub = [r for r in rows if r["split"] == split]
    c = Counter()
    for r in sub:
        c.update(r["tags"])
    return {"recordings": len({r["recording"] for r in sub}), "rows": len(sub),
            "hours": round(sum(r["duration"] for r in sub) / 3600, 2),
            "rows_with_tags": sum(1 for r in sub if r["tags"]), "tags": {k: c[k] for k in KINDS}}


rt = Counter()
for r in chosen:
    rt.update(r["tags"])
stats = {"train": summary("train"), "test": summary("test"),
         "roundtrip": {"rows": len(chosen), "rows_without_tags": sum(1 for r in chosen if not r["tags"]),
                       "tags": {k: rt[k] for k in KINDS}, "voices": sum(len(v) for v in speakers.values()),
                       "rows_by_language": dict(Counter(r["language"] for r in chosen))},
         "settings": {k: v for k, v in vars(args).items() if k not in ("hf", "out")}}
json.dump(stats, open(args.out / "split.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
print("SPLIT_DONE")
