#!/usr/bin/env python3
"""Speech tokens for the round trip's rows with the tags amplified at generation. RUNS ON GPUs, in .venv-rt.

    python -m roundtrip.tts_guided --rt $MELATI_DATA/roundtrip6 --model <checkpoint> --name ft_g2 --scale 2 --gpus 0,1,2,3

Every step is computed twice, once on the row's tagged text and once on the same text with every tag removed, in the
same voice, and the next token is drawn from

    log p = log p(plain) + scale * (log p(tagged) - log p(plain))

so scale 1 is the tagged text alone, and a larger scale moves the speech further in the direction the tags move it
(classifier-free guidance, with the untagged text as the unconditional branch). No training: the TTS already knows
both texts, since most rows it was trained on hold no tag. The same token is given to both branches.

Sampling follows tts_generate.py (temperature 0.8, repetition penalty 1.15 over the row's own speech tokens), drawn
from the speech tokens and the end token only. It is another sampler than vLLM's, so compare a scale with --scale 1
of this script, not with tts_generate.py's files. Writes <rt>/gen/<name>/tokens.jsonl like tts_generate.py.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

from roundtrip.tags import words


def worker(rank, gpus, rows, a):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[rank])
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed + rank)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    end = tok.convert_tokens_to_ids("<|im_end|>")
    if tok.pad_token_id is None:
        tok.pad_token_id = end
    s0 = tok.convert_tokens_to_ids("<|s_0|>")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    V = model.get_output_embeddings().weight.shape[0]
    allowed = torch.full((V,), float("-inf"), device="cuda")
    allowed[s0:s0 + 65536] = 0
    allowed[end] = 0
    mine = sorted(rows[rank::len(gpus)], key=lambda r: -len(r["text"]))
    out = a.rt / "gen" / a.name / f"tokens.part{rank}"
    with open(out, "w") as f, torch.no_grad():
        for k in range(0, len(mine), a.batch):
            chunk = mine[k:k + a.batch]
            B = len(chunk)
            prompts = [f"<|im_start|>{r['voice_name']}: {r['text']}<|speech_start|>" for r in chunk] + \
                      [f"<|im_start|>{r['voice_name']}: {words(r['text'])}<|speech_start|>" for r in chunk]
            enc = tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
            ids, mask, past = enc.input_ids, enc.attention_mask, None
            seen = torch.zeros((B, V), dtype=torch.bool, device="cuda")       # the speech tokens a row has spoken
            codes = [[] for _ in chunk]
            done = torch.zeros(B, dtype=torch.bool, device="cuda")
            for _ in range(a.max_tokens):
                o = model(input_ids=ids, attention_mask=mask, past_key_values=past, use_cache=True)
                past = o.past_key_values
                lg = o.logits[:, -1].float()
                pen = torch.cat([seen, seen])
                lg = torch.where(pen, torch.where(lg > 0, lg / a.repetition_penalty, lg * a.repetition_penalty), lg)
                lp = torch.log_softmax(lg + allowed, -1)
                both = lp[B:] + a.scale * (lp[:B] - lp[B:])
                both = torch.nan_to_num(both, nan=float("-inf"), neginf=float("-inf"))
                nxt = torch.multinomial(torch.softmax(both / a.temperature, -1), 1)[:, 0]
                nxt = torch.where(done, torch.full_like(nxt, end), nxt)
                for j in (~done & (nxt != end)).nonzero()[:, 0].tolist():
                    codes[j].append(int(nxt[j]) - s0)
                seen[torch.arange(B, device="cuda"), nxt] = True
                seen[:, end] = False
                done |= nxt == end
                if bool(done.all()):
                    break
                ids = torch.cat([nxt, nxt])[:, None]
                mask = torch.cat([mask, torch.ones((2 * B, 1), dtype=mask.dtype, device="cuda")], 1)
            for r, c, d in zip(chunk, codes, done.tolist()):
                f.write(json.dumps({"id": r["id"], "text": r["text"], "tagged_text": r["tagged_text"],
                                    "voice": r["voice_name"], "language": r["language"], "codes": c, "finished": d},
                                   ensure_ascii=False) + "\n")
            f.flush()
            print(f"[guided {rank}] {min(k + a.batch, len(mine))}/{len(mine)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--voice", default=None)
    ap.add_argument("--rows", default="roundtrip.jsonl")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--batch", type=int, default=48, help="rows a step (twice as many sequences)")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--repetition-penalty", type=float, default=1.15)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.rt / a.rows)][:a.limit]
    for r in rows:
        r["text"] = r["tagged_text"]
        r["voice_name"] = a.voice or f"melati_{r['voice']}"
    gpus = a.gpus.split(",")
    d = a.rt / "gen" / a.name
    d.mkdir(parents=True, exist_ok=True)
    ps = [mp.get_context("spawn").Process(target=worker, args=(i, gpus, rows, a)) for i in range(len(gpus))]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    got = {}
    for i in range(len(gpus)):
        for line in open(d / f"tokens.part{i}"):
            got[json.loads(line)["id"]] = line
        (d / f"tokens.part{i}").unlink()
    with open(d / "tokens.jsonl", "w") as f:
        for r in rows:
            f.write(got[r["id"]])
    fin = sum(json.loads(x)["finished"] for x in got.values())
    print(f"{len(rows)} rows, {fin} ended by themselves")
    print("GENERATE_DONE")


if __name__ == "__main__":
    main()
