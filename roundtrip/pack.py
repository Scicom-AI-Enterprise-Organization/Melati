#!/usr/bin/env python3
"""The TTS fine-tune's training blocks: each train row one document, packed greedily into blocks of --block tokens.

    python -m roundtrip.pack --rt $MELATI_DATA/roundtrip --model Scicom-intl/Multilingual-Expressive-TTS-1.7B

A document is the released model's own TTS format, with the row's tagged text:

    <|im_start|>melati_<speaker>: <tagged_text><|speech_start|><|s_..|>...<|im_end|>

--no-voice names no speaker in a share of the documents (`<|im_start|>melati: ...`). A speaker's name tells the
model most of how that speaker sounds, so a tag the speaker wears often adds little beside it (roundtrip/by_voice.py);
with no name, the text and its tags are all that decide the delivery. `tts_generate.py --voice melati` asks for it.

Writes <rt>/pack/blocks-NNNN.parquet (input_ids, and lens: the documents' lengths in the block, which the trainer
keeps apart) and <rt>/pack/stats.json.
"""
import argparse
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from roundtrip.tags import repeats

ap = argparse.ArgumentParser()
ap.add_argument("--rt", type=Path, required=True)
ap.add_argument("--model", default="Scicom-intl/Multilingual-Expressive-TTS-1.7B")
ap.add_argument("--block", type=int, default=10240)
ap.add_argument("--per-file", type=int, default=2000, help="blocks a file")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, default=None, help="default <rt>/pack")
ap.add_argument("--oversample", type=int, default=0, help="show rows of a kind with fewer tags about this often")
ap.add_argument("--oversample-cap", type=int, default=8, help="but a row at most this many times")
ap.add_argument("--no-voice", type=float, default=0.0, help="the share of documents that name no speaker")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
s0 = tok.convert_tokens_to_ids("<|s_0|>")
assert tok.convert_tokens_to_ids("<|s_65535|>") == s0 + 65535, "the speech tokens are not one contiguous range"
end = tok.convert_tokens_to_ids("<|im_end|>")

meta = pq.read_table(args.rt / "meta.parquet", columns=["id", "speaker", "tagged_text", "split"]).to_pylist()
meta = {r["id"]: r for r in meta if r["split"] == "train"}
codes = {}
for p in sorted((args.rt / "codes").glob("*.parquet")):
    t = pq.read_table(p)
    codes.update(zip(t.column("id").to_pylist(), t.column("codes").to_pylist()))
ids = sorted(i for i in codes if i in meta)
missing = len(meta) - len(ids)

ids = [i for i, k in zip(ids, repeats([meta[i]["tagged_text"] for i in ids], args.oversample, args.oversample_cap)) for _ in range(k)]
rng = random.Random(args.seed + 1)
unnamed = [rng.random() < args.no_voice for _ in ids]
prompts = [f"<|im_start|>{'melati' if u else 'melati_' + meta[i]['speaker']}: {meta[i]['tagged_text']}<|speech_start|>"
           for i, u in zip(ids, unnamed)]
docs, text_tokens = [], 0
for k in range(0, len(ids), 4096):
    enc = tok(prompts[k:k + 4096], add_special_tokens=False).input_ids
    for i, p in zip(ids[k:k + 4096], enc):
        text_tokens += len(p)
        docs.append(p + [s0 + c for c in codes[i]] + [end])
too_long = sum(1 for d in docs if len(d) > args.block)
docs = [d for d in docs if len(d) <= args.block]
random.Random(args.seed).shuffle(docs)

out = args.out or args.rt / "pack"
out.mkdir(parents=True, exist_ok=True)
blocks, cur, lens = [], [], []
for d in docs:
    if len(cur) + len(d) > args.block:
        blocks.append((cur, lens)); cur, lens = [], []
    cur = cur + d; lens.append(len(d))
if cur:
    blocks.append((cur, lens))
for n, k in enumerate(range(0, len(blocks), args.per_file)):
    part = blocks[k:k + args.per_file]
    pq.write_table(pa.table({"input_ids": pa.array([b for b, _ in part], type=pa.list_(pa.uint32())),
                             "lens": pa.array([ln for _, ln in part], type=pa.list_(pa.uint32()))}),
                   out / f"blocks-{n:04d}.parquet")
tokens = sum(len(b) for b, _ in blocks)
stats = {"documents": len(docs), "unnamed": sum(unnamed), "rows_without_codes": missing, "too_long": too_long,
         "blocks": len(blocks), "tokens": tokens, "text_tokens": text_tokens,
         "fill": round(tokens / (len(blocks) * args.block), 4)}
json.dump(stats, open(out / "stats.json", "w"), indent=1)
print(json.dumps(stats))
print("PACK_DONE")
