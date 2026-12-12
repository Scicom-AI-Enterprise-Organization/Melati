#!/usr/bin/env python3
"""The rows a round speaks, from a meta.parquet that already holds the split (roundtrip/split.py's, or
roundtrip/candidates.py's with the same split and new tags). CPU.

    python -m roundtrip.pick --rt $MELATI_DATA/roundtrip2 --speakers $MELATI_DATA/roundtrip/speakers.json

Writes into --rt:
- roundtrip.jsonl: up to --per-kind test rows holding each kind (as recorded, with the round's tags) and as many with
  none, each with a voice from --speakers;
- inserted.jsonl: for every kind, --inserted untagged test rows given one tag of that kind (a point tag after a word
  that ends a clause, drawn at random, else at the end; a scope around the whole text). Every kind gets a controlled
  test this way, even one the test recordings hold a handful of: does the TTS perform the tag where it was asked, and
  does the STT hear it there.
  The same rows with no tag are the control (their ids are the `none` rows' own).
- pick.json: the counts.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from roundtrip.tags import KINDS, SOUNDS, tags

ap = argparse.ArgumentParser()
ap.add_argument("--rt", type=Path, required=True)
ap.add_argument("--speakers", type=Path, required=True)
ap.add_argument("--per-kind", type=int, default=200)
ap.add_argument("--inserted", type=int, default=60)
ap.add_argument("--min-s", type=float, default=2.0)
ap.add_argument("--max-s", type=float, default=20.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--kinds", default="", help="comma-separated: pick and insert only these kinds (default: all)")
args = ap.parse_args()
if args.kinds:
    KINDS = [k for k in KINDS if k in args.kinds.split(",")]
rng = random.Random(args.seed)
speakers = json.load(open(args.speakers))

cols = ["id", "language", "tagged_text", "duration", "split", "squeezed_words"]
rows = [r for r in pq.read_table(args.rt / "meta.parquet", columns=cols).to_pylist() if r["split"] == "test"]
ok = [r for r in rows if args.min_s <= r["duration"] <= args.max_s and not r["squeezed_words"]]
for r in ok:
    r["tags"] = tags(r["tagged_text"])
rng.shuffle(ok)
chosen, seen = [], set()
for kind in KINDS:
    for r in [r for r in ok if r["tags"][kind]][:args.per_kind]:
        if r["id"] not in seen:
            seen.add(r["id"]); chosen.append(r)
plain = [r for r in ok if not r["tags"]]
for r in plain[:args.per_kind]:
    seen.add(r["id"]); chosen.append(r)
with open(args.rt / "roundtrip.jsonl", "w") as f:
    for i, r in enumerate(chosen):
        f.write(json.dumps({"id": r["id"], "tagged_text": r["tagged_text"], "language": r["language"],
                            "duration": r["duration"], "voice": speakers[i % len(speakers)]}, ensure_ascii=False) + "\n")

# inserted tags: untagged rows not among the `none` rows above, a new set for every kind
pool = plain[args.per_kind:]
ins = []
for n, kind in enumerate(KINDS):
    for j, r in enumerate(pool[n * args.inserted:(n + 1) * args.inserted]):
        w = r["tagged_text"].split()
        if kind in SOUNDS:
            # after a word that ends a clause, where a speaker would laugh or pause; the end of the text if none
            ends = [i + 1 for i, x in enumerate(w[:-1]) if x[-1] in ",.?!;:"]
            k = rng.choice(ends) if ends else len(w)
            text = " ".join(w[:k] + [f"[{kind}]"] + w[k:])
        else:
            text = f"<{kind}>{r['tagged_text']}</{kind}>"
        ins.append({"id": f"{r['id']}~{kind}", "tagged_text": text, "language": r["language"],
                    "duration": r["duration"], "voice": speakers[j % len(speakers)], "kind": kind})
with open(args.rt / "inserted.jsonl", "w") as f:
    for r in ins:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

have = Counter()
for r in chosen:
    have.update(r["tags"])
stats = {"test_rows": len(rows), "speakable": len(ok), "roundtrip_rows": len(chosen),
         "roundtrip_tags": {k: have[k] for k in KINDS}, "inserted_rows": len(ins),
         "inserted_per_kind": dict(Counter(r["kind"] for r in ins))}
json.dump(stats, open(args.rt / "pick.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
print("PICK_DONE")
