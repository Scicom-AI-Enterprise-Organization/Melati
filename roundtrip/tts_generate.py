#!/usr/bin/env python3
"""Speech tokens for the round trip's test rows, from a TTS checkpoint, with vLLM. RUNS ON GPUs.

    python -m roundtrip.tts_generate --rt $MELATI_DATA/roundtrip --model <checkpoint> --name ft_tagged
    python -m roundtrip.tts_generate ... --name ft_plain --plain          # the same rows with every tag removed
    python -m roundtrip.tts_generate ... --model Scicom-intl/Multilingual-Expressive-TTS-1.7B --name base_tagged \
        --voice multilingual-tts_audio_Grace

Writes <rt>/gen/<name>/tokens.jsonl: id, prompt text, voice, codes. The released model's sampling (temperature 0.8,
repetition penalty 1.15), seeded. Each row is spoken by its `voice` from roundtrip.jsonl (a train speaker, as
`melati_<speaker>`) unless --voice names one voice for all.
"""
import argparse
import json
import re
from pathlib import Path

from roundtrip.tags import words

ap = argparse.ArgumentParser()
ap.add_argument("--rt", type=Path, required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--plain", action="store_true")
ap.add_argument("--voice", default=None)
ap.add_argument("--tp", type=int, default=1)
ap.add_argument("--limit", type=int, default=None, help="the first N rows, a smoke test")
ap.add_argument("--mem", type=float, default=0.85, help="the share of each GPU vLLM may take")
ap.add_argument("--max-tokens", type=int, default=2000, help="40 s of speech")
ap.add_argument("--rows", default="roundtrip.jsonl", help="in --rt: roundtrip.jsonl, or roundtrip/pick.py's inserted.jsonl")
args = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

rows = [json.loads(x) for x in open(args.rt / args.rows)][:args.limit]
tok = AutoTokenizer.from_pretrained(args.model)
prompts = []
for r in rows:
    r["text"] = words(r["tagged_text"]) if args.plain else r["tagged_text"]
    r["voice_name"] = args.voice or f"melati_{r['voice']}"
    prompts.append({"prompt_token_ids": tok(f"<|im_start|>{r['voice_name']}: {r['text']}<|speech_start|>",
                                            add_special_tokens=False).input_ids})
end = tok.convert_tokens_to_ids("<|im_end|>")
llm = LLM(args.model, tensor_parallel_size=args.tp, max_model_len=4096, gpu_memory_utilization=args.mem, seed=0,
          dtype="bfloat16")
sp = SamplingParams(temperature=0.8, repetition_penalty=1.15, max_tokens=args.max_tokens, stop_token_ids=[end],
                    seed=0, skip_special_tokens=False)
outs = llm.generate(prompts, sp)
out = args.rt / "gen" / args.name
out.mkdir(parents=True, exist_ok=True)
pat = re.compile(r"<\|s_(\d+)\|>")
with open(out / "tokens.jsonl", "w") as f:
    for r, o in zip(rows, outs):
        codes = [int(c) for c in pat.findall(o.outputs[0].text)]
        f.write(json.dumps({"id": r["id"], "text": r["text"], "tagged_text": r["tagged_text"], "voice": r["voice_name"],
                            "language": r["language"], "codes": codes,
                            "finished": o.outputs[0].finish_reason == "stop"}, ensure_ascii=False) + "\n")
print(f"{len(rows)} rows, {sum(1 for o in outs if o.outputs[0].finish_reason == 'stop')} ended by themselves")
print("GENERATE_DONE")
