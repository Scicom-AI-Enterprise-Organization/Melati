#!/usr/bin/env python3
"""A third opinion on the round trip's audio: CharlesNi/Multilingual-NVASR, NV-Bench's own scorer, which never saw
Melati's labels. CPU or GPU, in .venv-nvasr (deploy/box_nvasr_setup.sh).

    python -m roundtrip.nvasr_judge --rt $MELATI_DATA/roundtrip2 --source real --source gen:ft_tagged \
        --source gen:ft_plain --source gen:ft_inserted [--device cpu --procs 16]

Its sound tags are mapped to Melati's ([Laughter] -> [laughs], [Cough] -> [coughs], [Sigh] -> [sighs],
[Breathing] -> [breathes], [Crying] -> [cries]); its interjections ([Surprise-oh], [Uhm], ...) are words to Melati
and are dropped. It knows Chinese and English: on Malay its words are wrong, but a laugh is a laugh. Writes
<rt>/eval/nvasr/<source>.jsonl (id, ref, raw, hyp) and score.json (roundtrip.stt_eval.score, on the five kinds both
know).
"""
import argparse
import json
import multiprocessing as mp
import os
import re
from pathlib import Path

TO_MELATI = {"Laughter": "laughs", "Cough": "coughs", "Sigh": "sighs", "Breathing": "breathes", "Crying": "cries"}
SHARED = set(TO_MELATI.values())
TAG = re.compile(r"\[([A-Za-z]+(?:-[a-z]+)?)\]")
SPECIAL = re.compile(r"<\|[^|]*\|>")


def to_melati(raw: str) -> str:
    text = SPECIAL.sub(" ", raw)
    text = TAG.sub(lambda m: f" [{TO_MELATI[m.group(1)]}] " if m.group(1) in TO_MELATI else " ", text)
    return " ".join(text.split())


def only_shared(text: str) -> str:
    """Melati's text with every tag the judge cannot write removed, so it is scored only on what it knows."""
    return re.sub(r"\[([a-z][a-z ]*[a-z])\]", lambda m: m.group(0) if m.group(1) in SHARED else " ",
                  re.sub(r"</?[a-z]+>", " ", text))


def worker(rank, n, items, model_dir, device, out, threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from funasr import AutoModel

    torch.set_num_threads(threads)
    m = AutoModel(model=model_dir, device=device, disable_update=True, log_level="ERROR")
    with open(f"{out}.part{rank}", "w") as f:
        for it in items[rank::n]:
            if "pcm" in it:
                p, off, k = it["pcm"]
                x = np.memmap(p, dtype=np.int16, mode="r")[off:off + k].astype(np.float32) / 32768
            else:
                x, sr = sf.read(it["wav"], dtype="float32")
                x = soxr.resample(x, sr, 16000) if sr != 16000 else x
            raw = m.generate(input=x, language="auto", use_itn=True)[0]["text"]
            f.write(json.dumps({"id": it["id"], "ref": only_shared(it["ref"]), "raw": raw, "hyp": to_melati(raw)},
                               ensure_ascii=False) + "\n")
            f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--model-dir", default=None, help="default: the Hub snapshot of CharlesNi/Multilingual-NVASR")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    from roundtrip.stt_eval import load_items, score

    model_dir = a.model_dir
    if not model_dir:
        from huggingface_hub import snapshot_download
        model_dir = snapshot_download("CharlesNi/Multilingual-NVASR")
    d = a.rt / "eval" / "nvasr"
    d.mkdir(parents=True, exist_ok=True)
    scores = {}
    for source in a.source:
        items = load_items(a.rt, source, 2000)
        out = d / f"{source.replace(':', '_')}.jsonl"
        mp.set_start_method("spawn", force=True)
        procs = [mp.Process(target=worker, args=(r, a.procs, items, model_dir, a.device, str(out), a.threads))
                 for r in range(a.procs)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        with open(out, "w") as f:
            for r in range(a.procs):
                part = Path(f"{out}.part{r}")
                f.write(part.read_text())
                part.unlink()
        scores[source] = score(out)
        print(source, json.dumps(scores[source]), flush=True)
    (d / "score.json").write_text(json.dumps(scores, indent=1))
    print("NVASR_JUDGE_DONE")


if __name__ == "__main__":
    main()
