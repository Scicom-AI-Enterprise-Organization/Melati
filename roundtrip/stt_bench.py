#!/usr/bin/env python3
"""The tag-writing Whisper as a plain transcriber, on read speech that holds no tags: FLEURS. RUNS ON A GPU.

    python -m roundtrip.stt_bench --model $MELATI_DATA/roundtrip6/stt/final --name tags \\
        --model openai/whisper-large-v3 --name base --langs ms,en,id,zh --out results/roundtrip/stt_fleurs.json

FLEURS is sentences read aloud, so it answers two things the round trip cannot. What the fine-tune cost in words:
the word error rate of each model on the same clips (character error rate for a language written without spaces),
with any tag removed from the answer first. And how often the model writes a tag where there is nothing to tag:
the share of clips given one, and the tags by kind. Both models decode the same way (greedy, the language given, the
transcribe task, no suppressed tokens), which is how the round trip's own scoring decodes.

The test shards come from the Hub (`google/fleurs`, parquet-data/<config>/test-*.parquet), so the box needs the Hub.
Writes aggregate numbers only: no clip id and no text.
"""
import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "asr" / "bench"))

CODES = {"ms": "ms_my", "en": "en_us", "id": "id_id", "zh": "cmn_hans_cn", "ta": "ta_in", "ja": "ja_jp", "ar": "ar_eg",
         "th": "th_th", "vi": "vi_vn", "hi": "hi_in", "ko": "ko_kr", "fr": "fr_fr", "de": "de_de", "es": "es_419",
         "yue": "yue_hant_hk", "ru": "ru_ru", "pt": "pt_br", "it": "it_it", "tr": "tr_tr"}
NO_SPACES = {"zh", "ja", "th", "yue", "ko"}


def clips(lang, limit):
    """[(float32 audio at 16 kHz, reference)] of a language's test split."""
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr
    from huggingface_hub import hf_hub_download, list_repo_files

    code = CODES[lang]
    shards = sorted(f for f in list_repo_files("google/fleurs", repo_type="dataset")
                    if f.startswith(f"parquet-data/{code}/test-") and f.endswith(".parquet"))
    out = []
    for s in shards:
        t = pq.read_table(hf_hub_download("google/fleurs", s, repo_type="dataset"), columns=["audio", "transcription"])
        for a, ref in zip(t.column("audio").to_pylist(), t.column("transcription").to_pylist()):
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            out.append((soxr.resample(x, sr, 16000) if sr != 16000 else x, ref))
            if limit and len(out) >= limit:
                return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--name", action="append", required=True)
    ap.add_argument("--langs", default="ms,en,id,zh")
    ap.add_argument("--limit", type=int, default=0, help="clips a language (default: the whole test split)")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert len(a.model) == len(a.name)
    import torch
    from metrics import _edit, normalise
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from roundtrip.tags import tags, words

    langs = a.langs.split(",")
    data = {lang: clips(lang, a.limit) for lang in langs}
    for lang in langs:
        print(f"[fleurs] {lang}: {len(data[lang])} clips, {sum(len(x) for x, _ in data[lang]) / 16000 / 3600:.2f} h", flush=True)
    res = {"dataset": "google/fleurs, test", "decoding": "greedy, language given, transcribe, no suppressed tokens",
           "models": {}}
    for path, name in zip(a.model, a.name):
        proc = WhisperProcessor.from_pretrained(path)
        model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
        model.generation_config.suppress_tokens = None
        per = {}
        for lang in langs:
            order = sorted(range(len(data[lang])), key=lambda i: len(data[lang][i][0]))
            hyp = [None] * len(order)
            for k in range(0, len(order), a.batch):
                idx = order[k:k + a.batch]
                feats = proc.feature_extractor([data[lang][i][0][:480000] for i in idx], sampling_rate=16000,
                                               return_tensors="pt").input_features
                with torch.no_grad():
                    ids = model.generate(feats.cuda().to(torch.bfloat16), language=lang, task="transcribe",
                                         max_new_tokens=440, num_beams=1)
                for i, h in zip(idx, proc.batch_decode(ids, skip_special_tokens=True)):
                    hyp[i] = h.strip()
            unit = (lambda s: list(normalise(s).replace(" ", ""))) if lang in NO_SPACES else (lambda s: normalise(s).split())
            edits = n_ref = tagged = empty = 0
            kinds = Counter()
            for (_, ref), h in zip(data[lang], hyp):
                found = tags(h)
                kinds.update(found); tagged += bool(found)
                r, w = unit(ref), unit(words(h))
                edits += _edit(r, w); n_ref += len(r); empty += not w
            per[lang] = {"clips": len(hyp), "unit": "character" if lang in NO_SPACES else "word",
                         "error_rate": round(edits / max(n_ref, 1), 4), "reference_units": n_ref,
                         "clips_given_a_tag": tagged, "clips_returned_empty": empty,
                         "tags_written": dict(kinds.most_common())}
            print(name, lang, json.dumps(per[lang]), flush=True)
        res["models"][name] = per
        del model
        torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print("STT_BENCH_DONE")


if __name__ == "__main__":
    main()
