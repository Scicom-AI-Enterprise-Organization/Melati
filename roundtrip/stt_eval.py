#!/usr/bin/env python3
"""Transcribe the round trip's audio with a Whisper checkpoint and score its tags. RUNS ON GPUs.

    python -m roundtrip.stt_eval --rt $MELATI_DATA/roundtrip --stt <checkpoint> --stt-name ft \
        --source real --source gen:ft_tagged --source gen:ft_plain --gpus 0,1,2,3

Sources: `real` is the round-trip rows' own recorded audio, `random` --random test rows of the recordings at large,
`gen:<name>` the TTS audio in <rt>/gen/<name>/wav. The reference is the text the audio was made from: Melati's
tagged text for real audio, the TTS prompt for generated audio (no tag at all for a --plain generation). The language
is given, as the pipeline gives it. Writes <rt>/eval/<stt-name>/<source>.jsonl (id, ref, hyp) and score.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
from collections import Counter
from pathlib import Path


def load_items(rt: Path, source: str, n_random: int):
    import pyarrow.parquet as pq

    if source in ("real", "random") or source.startswith(("fold:", "split:")):
        if source == "real":
            want = {json.loads(x)["id"] for x in open(rt / "roundtrip.jsonl")}
        elif source == "random":
            meta = pq.read_table(rt / "meta.parquet", columns=["id", "split", "duration"]).to_pylist()
            pool = sorted(r["id"] for r in meta if r["split"] == "test" and r["duration"] <= 30)
            want = set(random.Random(1).sample(pool, n_random))
        elif source.startswith("split:"):
            meta = pq.read_table(rt / "meta.parquet", columns=["id", "split"]).to_pylist()
            want = {r["id"] for r in meta if r["split"] == source.split(":", 1)[1]}
        else:
            # the train rows of one fold (roundtrip.tags.fold), for a model trained with --hold-out on that fold
            from roundtrip.tags import fold, parse_fold
            i, n, salt = parse_fold(source.split(":", 1)[1])
            meta = pq.read_table(rt / "meta.parquet", columns=["id", "recording", "split"]).to_pylist()
            want = {r["id"] for r in meta if r["split"] == "train" and fold(r["recording"], n, salt) == i}
        meta = {r["id"]: r for r in pq.read_table(rt / "meta.parquet", columns=["id", "language", "tagged_text"])
                .to_pylist() if r["id"] in want}
        items = []
        for j in sorted((rt / "pcm").glob("*.json")):
            idx = json.load(open(j))
            for rid, off, n in zip(idx["ids"], idx["offsets"], idx["lengths"]):
                if rid in meta:
                    items.append({"id": rid, "ref": meta[rid]["tagged_text"], "language": meta[rid]["language"],
                                  "pcm": [str(rt / "pcm" / f"{j.stem}.bin"), off, n]})
        return items
    name = source.split(":", 1)[1]
    items = []
    for line in open(rt / "gen" / name / "tokens.jsonl"):
        r = json.loads(line)
        wav = rt / "gen" / name / "wav" / f"{r['id']}.wav"
        if wav.exists():
            items.append({"id": r["id"], "ref": r["text"], "language": r["language"], "wav": str(wav)})
    return items


def worker(rank, gpus, items, stt, out, batch, timestamps=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[rank])
    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(stt)
    model = WhisperForConditionalGeneration.from_pretrained(stt, torch_dtype=torch.bfloat16).cuda().eval()
    model.generation_config.suppress_tokens = None    # "[" and "<" are in large-v3's list: no tag could be written
    mine = items[rank::len(gpus)]
    with open(out.with_suffix(f".part{rank}"), "w") as f:
        by_lang = {}
        for it in mine:
            by_lang.setdefault(it["language"], []).append(it)
        for lang, its in by_lang.items():
            for k in range(0, len(its), batch):
                chunk = its[k:k + batch]
                audio = []
                for it in chunk:
                    if "pcm" in it:
                        p, off, n = it["pcm"]
                        x = np.memmap(p, dtype=np.int16, mode="r")[off:off + min(n, 480000)].astype(np.float32) / 32768
                    else:
                        x, sr = sf.read(it["wav"], dtype="float32")
                        x = soxr.resample(x, sr, 16000)[:480000]
                    audio.append(x)
                feats = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
                with torch.no_grad():
                    ids = model.generate(feats.cuda().to(torch.bfloat16), language=lang, task="transcribe",
                                         max_new_tokens=440, num_beams=1, return_timestamps=timestamps)
                if timestamps:                          # the answer with its <|0.00|> tokens, and without them
                    from roundtrip.timed import untimed
                    for it, h in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True, decode_with_timestamps=True)):
                        f.write(json.dumps({"id": it["id"], "ref": it["ref"], "hyp": untimed(h), "timed": h.strip()},
                                           ensure_ascii=False) + "\n")
                    continue
                for it, h in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
                    f.write(json.dumps({"id": it["id"], "ref": it["ref"], "hyp": h.strip()}, ensure_ascii=False) + "\n")


def score(path: Path):
    import jiwer

    from roundtrip.tags import KINDS, has_tags, match, tags, words

    rows = [json.loads(x) for x in open(path)]
    tp, nref, nhyp = Counter(), Counter(), Counter()
    for r in rows:
        for k, (a, b, c) in match(tags(r["ref"]), tags(r["hyp"])).items():
            tp[k] += a; nref[k] += b; nhyp[k] += c
    per = {}
    for k in sorted(set(KINDS) | set(nref) | set(nhyp)):
        per[k] = {"ref": nref[k], "hyp": nhyp[k], "both": tp[k],
                  "recall": round(tp[k] / nref[k], 4) if nref[k] else None,
                  "precision": round(tp[k] / nhyp[k], 4) if nhyp[k] else None}
    refs = [words(r["ref"]).lower() or "-" for r in rows]
    hyps = [words(r["hyp"]).lower() or "-" for r in rows]
    plain = [r for r in rows if not has_tags(r["ref"])]
    return {"rows": len(rows), "cer_words": round(jiwer.cer(refs, hyps), 4), "wer_words": round(jiwer.wer(refs, hyps), 4),
            "all_tags": {"ref": sum(nref.values()), "hyp": sum(nhyp.values()), "both": sum(tp.values())},
            "untagged_rows": len(plain), "untagged_rows_given_a_tag": sum(1 for r in plain if has_tags(r["hyp"])),
            "per_kind": per}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--stt", required=True)
    ap.add_argument("--stt-name", required=True)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--random", type=int, default=2000)
    ap.add_argument("--timestamps", action="store_true",
                    help="decode with timestamps; files and scores are named <source>_timed (roundtrip/timed_eval.py)")
    args = ap.parse_args()
    gpus = [int(g) for g in args.gpus.split(",")]
    d = args.rt / "eval" / args.stt_name
    d.mkdir(parents=True, exist_ok=True)
    mp.set_start_method("spawn")
    scores = json.load(open(d / "score.json")) if (d / "score.json").exists() else {}
    for source in args.source:
        out = d / f"{source.replace(':', '_').replace('/', 'of')}{'_timed' if args.timestamps else ''}.jsonl"
        items = load_items(args.rt, source, args.random)
        procs = [mp.Process(target=worker, args=(r, gpus, items, args.stt, out, args.batch, args.timestamps))
                 for r in range(len(gpus))]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        with open(out, "w") as f:
            for r in range(len(gpus)):
                part = out.with_suffix(f".part{r}")
                f.write(part.read_text()); part.unlink()
        key = source + ("_timed" if args.timestamps else "")
        scores[key] = score(out)
        print(key, json.dumps(scores[key]))
        # read again and write whole: other runs may judge into the same folder at the same time
        now = json.load(open(d / "score.json")) if (d / "score.json").exists() else {}
        now[key] = scores[key]
        tmp = d / f"score.json.{os.getpid()}"
        json.dump(now, open(tmp, "w"), indent=1)
        os.replace(tmp, d / "score.json")
    print("STT_EVAL_DONE")
