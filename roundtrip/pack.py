#!/usr/bin/env python3
"""The TTS fine-tune's training blocks: each train row one document, packed greedily into blocks of --block tokens.

    python -m roundtrip.pack --rt $MELATI_DATA/roundtrip --model Scicom-intl/Multilingual-Expressive-TTS-1.7B

A document is the released model's own TTS format, with the row's tagged text:

    <|im_start|>melati_<speaker>: <tagged_text><|speech_start|><|s_..|>...<|im_end|>

--no-voice names no speaker in a share of the documents (`<|im_start|>melati: ...`). A speaker's name tells the
model most of how that speaker sounds, so a tag the speaker wears often adds little beside it (roundtrip/by_voice.py);
with no name, the text and its tags are all that decide the delivery. `tts_generate.py --voice melati` asks for it.
A row whose `speaker` is empty always names none (a source whose speakers have a clip or two each).

--events names roundtrip/event_times.py's file: where each point tag's sound is in the row's audio. The speech tokens
of those stretches (50 a second) are written beside each block as `wspans` (start and end in the block, a pair a
stretch), for `tts_train.py --event-weight` to count more in the loss. The blocks themselves do not change.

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
ap.add_argument("--events", type=Path, default=None, help="roundtrip/event_times.py's file")
ap.add_argument("--token-rate", type=float, default=50.0, help="speech tokens a second")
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
unnamed = [rng.random() < args.no_voice or not meta[i]["speaker"] for i in ids]   # a row with no speaker names none
prompts = [f"<|im_start|>{'melati' if u else 'melati_' + meta[i]['speaker']}: {meta[i]['tagged_text']}<|speech_start|>"
           for i, u in zip(ids, unnamed)]
events = {}
if args.events:
    t = pq.read_table(args.events)
    events = {i: list(zip(a, b)) for i, a, b in zip(t.column("id").to_pylist(), t.column("t0").to_pylist(),
                                                    t.column("t1").to_pylist())}
docs, spans, text_tokens = [], [], 0
for k in range(0, len(ids), 4096):
    enc = tok(prompts[k:k + 4096], add_special_tokens=False).input_ids
    for i, p in zip(ids[k:k + 4096], enc):
        text_tokens += len(p)
        docs.append(p + [s0 + c for c in codes[i]] + [end])
        n = len(codes[i])
        sp = [(len(p) + min(n, int(a * args.token_rate)), len(p) + min(n, int(b * args.token_rate) + 1))
              for a, b in events.get(i, ())]
        spans.append([x for x in sp if x[1] > x[0]])
too_long = sum(1 for d in docs if len(d) > args.block)
keep = [len(d) <= args.block for d in docs]
docs = [d for d, k in zip(docs, keep) if k]
spans = [s for s, k in zip(spans, keep) if k]
order = list(range(len(docs)))
random.Random(args.seed).shuffle(order)                 # the order shuffling the documents themselves gives
docs, spans = [docs[i] for i in order], [spans[i] for i in order]

out = args.out or args.rt / "pack"
out.mkdir(parents=True, exist_ok=True)
blocks, cur, lens, ws = [], [], [], []
for d, sp in zip(docs, spans):
    if len(cur) + len(d) > args.block:
        blocks.append((cur, lens, ws)); cur, lens, ws = [], [], []
    ws += [x + len(cur) for a, b in sp for x in (a, b)]
    cur = cur + d; lens.append(len(d))
if cur:
    blocks.append((cur, lens, ws))
for n, k in enumerate(range(0, len(blocks), args.per_file)):
    part = blocks[k:k + args.per_file]
    cols = {"input_ids": pa.array([b[0] for b in part], type=pa.list_(pa.uint32())),
            "lens": pa.array([b[1] for b in part], type=pa.list_(pa.uint32()))}
    if args.events:
        cols["wspans"] = pa.array([b[2] for b in part], type=pa.list_(pa.uint32()))
    pq.write_table(pa.table(cols), out / f"blocks-{n:04d}.parquet")
tokens = sum(len(b[0]) for b in blocks)
stats = {"documents": len(docs), "unnamed": sum(unnamed), "rows_without_codes": missing, "too_long": too_long,
         "blocks": len(blocks), "tokens": tokens, "text_tokens": text_tokens,
         "fill": round(tokens / (len(blocks) * args.block), 4)}
if args.events:
    stats["event_documents"] = sum(1 for s in spans if s)
    stats["event_tokens"] = sum(b - a for s in spans for a, b in s)
json.dump(stats, open(out / "stats.json", "w"), indent=1)
print(json.dumps(stats))
print("PACK_DONE")
