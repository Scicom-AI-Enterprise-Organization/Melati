#!/usr/bin/env python3
"""How much of a recogniser's error on read speech is runaway repetition, and what a decoding guard does to it.
RUNS ON A GPU.

    python -m roundtrip.stt_loops --model $MELATI_DATA/roundtrip6/stt/final --name tags \\
        --model openai/whisper-large-v3 --name base --langs ms,en,id,zh --out results/roundtrip/stt_fleurs_loops.json

`stt_bench.py` gives one error rate a language. A greedy decoder that falls into a loop writes one syllable until
the token limit, and a few such clips can hold most of a language's errors. This script decodes the same FLEURS
test clips and counts the answers that are a loop by the transcription stage's own test (the answer's bytes
compress by more than 2.4), then gives the error rate with those clips left out. It does so under three decodings:

    greedy     as stt_bench.py decodes
    cap        greedy, with at most 15 tokens a second of audio (the pipeline's cap on a segment)
    fallback   Whisper's own guard: an answer whose tokens compress by more than 1.35 is decoded again at a
               higher temperature (0.2, 0.4, ... 1.0)

Writes aggregate numbers only: no clip id and no text.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "asr" / "bench"))

MODES = ("greedy", "cap", "fallback")
RATIO = 2.4            # melati's loop test on the answer's bytes
TOKENS_A_SECOND = 15


def looped(text):
    raw = text.encode()
    return len(raw) > 60 and len(raw) / len(zlib.compress(raw)) > RATIO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--name", action="append", required=True)
    ap.add_argument("--langs", default="ms,en,id,zh")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert len(a.model) == len(a.name)
    import torch
    from metrics import _edit, normalise
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from roundtrip.stt_bench import NO_SPACES, clips
    from roundtrip.tags import tags, words

    langs = a.langs.split(",")
    data = {lang: clips(lang, a.limit) for lang in langs}
    res = {"dataset": "google/fleurs, test", "loop_test": f"the answer's bytes compress by more than {RATIO}",
           "decodings": {"greedy": "greedy, language given, transcribe, no suppressed tokens",
                         "cap": f"greedy, at most {TOKENS_A_SECOND} tokens a second of audio",
                         "fallback": "decoded again at temperature 0.2 to 1.0 while the tokens compress by more than 1.35"},
           "models": {}}
    for path, name in zip(a.model, a.name):
        proc = WhisperProcessor.from_pretrained(path)
        model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
        model.generation_config.suppress_tokens = None
        res["models"][name] = {}
        for lang in langs:
            d = data[lang]
            unit = (lambda s: list(normalise(s).replace(" ", ""))) if lang in NO_SPACES else (lambda s: normalise(s).split())
            order = sorted(range(len(d)), key=lambda i: len(d[i][0]))
            per = {}
            for mode in a.modes.split(","):
                torch.manual_seed(0)
                hyp = [None] * len(d)
                for k in range(0, len(order), a.batch):
                    idx = order[k:k + a.batch]
                    feats = proc.feature_extractor([d[i][0][:480000] for i in idx], sampling_rate=16000,
                                                   return_tensors="pt").input_features
                    kw = {"max_new_tokens": 440}
                    if mode == "cap":
                        kw["max_new_tokens"] = min(440, int(TOKENS_A_SECOND * max(len(d[i][0]) for i in idx) / 16000) + 8)
                    if mode == "fallback":
                        kw.update(temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=1.35)
                    else:
                        kw["num_beams"] = 1
                    with torch.no_grad():
                        ids = model.generate(feats.cuda().to(torch.bfloat16), language=lang, task="transcribe", **kw)
                    for i, h in zip(idx, proc.batch_decode(ids, skip_special_tokens=True)):
                        hyp[i] = h.strip()
                e = n = loops = e2 = n2 = tagged = 0
                for (_, ref), h in zip(d, hyp):
                    r = unit(ref)
                    dist = _edit(r, unit(words(h)))
                    lp = looped(h)
                    e += dist; n += len(r); loops += lp; tagged += bool(tags(h))
                    if not lp:
                        e2 += dist; n2 += len(r)
                per[mode] = {"clips": len(d), "unit": "character" if lang in NO_SPACES else "word",
                             "error_rate": round(e / max(n, 1), 4), "looped_clips": loops,
                             "error_rate_without_them": round(e2 / max(n2, 1), 4), "clips_given_a_tag": tagged}
                print(name, lang, mode, json.dumps(per[mode]), flush=True)
            res["models"][name][lang] = per
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(res, indent=1) + "\n")
        del model
        torch.cuda.empty_cache()
    print("STT_LOOPS_DONE")


if __name__ == "__main__":
    main()
