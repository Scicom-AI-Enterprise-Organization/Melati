#!/usr/bin/env python3
"""The tag-writing Whisper as a Hub repository: stage it, check it the way its card says to use it, upload it.

    python -m roundtrip.stt_release build --ckpt $MELATI_DATA/roundtrip6/stt/final --card <roundtrip/stt_card.py's dir> \\
        --results results/roundtrip --out $MELATI_DATA/release/tags_whisper
    python -m roundtrip.stt_release check --model <folder or Hub id> --rt $MELATI_DATA/roundtrip6 --out <json>   # one GPU
    python -m roundtrip.stt_release push --out $MELATI_DATA/release/tags_whisper --repo Scicom-intl/<name>      # private
    python -m roundtrip.stt_release public --repo Scicom-intl/<name>

`build` copies the weights and the tokenizer as trained. The generation config is base whisper-large-v3's with
three changes: the task is stated ("transcribe": a fine-tune left to predict the task token can translate),
`suppress_tokens` is cleared (the stock list holds "[" and "<", so no tag could be written) and
`forced_decoder_ids` is cleared. The card's result files go in results/.

`check` is the card's own snippet (a transformers pipeline, the language given) on the round's recorded test rows
that hold a tag, and the same rows with nothing passed at all. It fails if the tags do not come back, which is what
a repository shipped with the stock suppression list would do. With --timestamps the rows are asked a third time
with `return_timestamps=True`, and nine in ten must come back as segments that each have a start and an end. `push` uploads to a private repository, so the check
can be run again from the Hub in an empty cache before `public` opens it.

`fallback` runs the card's second snippet (Whisper's temperature fallback, for a language the model did not train
on) through the pipeline and counts the answers that are a loop with and without it. `card` sends a new card, its
charts and the result files to a repository that exists, without the weights (deploy/box_rt_card_stt.sh).
"""
import argparse
import importlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from roundtrip.stt_card import RESULTS   # the files the card reads, shipped beside it

BASE = "openai/whisper-large-v3"


def build(a):
    from huggingface_hub import snapshot_download
    g = json.loads((Path(snapshot_download(BASE, allow_patterns=["generation_config.json"])) / "generation_config.json").read_text())
    g.update(task="transcribe", suppress_tokens=None, forced_decoder_ids=None)
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.ckpt.iterdir():
        if f.is_file() and f.name not in ("generation_config.json", "training_args.bin"):
            shutil.copy2(f, a.out / f.name)
    (a.out / "generation_config.json").write_text(json.dumps(g, indent=2) + "\n")
    (a.out / "results").mkdir(exist_ok=True)
    for name in (importlib.import_module(a.card_module).RESULTS if a.card_module else RESULTS):
        shutil.copy2(a.results / name, a.out / "results" / name)
    shutil.copy2(a.card / "README.md", a.out / "README.md")
    shutil.copytree(a.card / "figures", a.out / "figures", dirs_exist_ok=True)
    print("staged", sorted(p.name for p in a.out.iterdir()))


def check(a):
    import numpy as np
    import torch
    from transformers import pipeline

    from roundtrip.stt_eval import load_items
    from roundtrip.tags import match, tags

    items = [it for it in load_items(a.rt, "real", 0) if tags(it["ref"])]
    items = items[:: max(1, len(items) // a.rows)][:a.rows]
    audio = [np.memmap(it["pcm"][0], dtype=np.int16, mode="r")[it["pcm"][1]:it["pcm"][1] + min(it["pcm"][2], 480000)]
             .astype(np.float32) / 32768 for it in items]
    asr = pipeline("automatic-speech-recognition", str(a.model), torch_dtype=torch.bfloat16, device="cuda")
    out = {"model": str(a.model), "rows": len(items), "suppress_tokens": asr.model.generation_config.suppress_tokens}
    runs = [("language_given", True, False), ("nothing_passed", False, False)]
    runs += [("with_timestamps", True, True)] if a.timestamps else []
    for name, kw, ts in runs:
        both = ref = hyp = timed = 0
        kinds = Counter()
        for k in range(0, len(items), 16):
            chunk = items[k:k + 16]
            for lang in sorted({it["language"] for it in chunk}):
                idx = [i for i, it in enumerate(chunk) if it["language"] == lang]
                ins = [{"raw": audio[k + i], "sampling_rate": 16000} for i in idx]
                res = asr(ins, batch_size=len(ins), **({"return_timestamps": True} if ts else {}),
                          generate_kwargs={"language": lang, "task": "transcribe"} if kw else {})
                for i, r in zip(idx, res):
                    ch = r.get("chunks") or []
                    timed += bool(ch) and all(c["timestamp"][0] is not None and c["timestamp"][1] is not None
                                              and c["timestamp"][0] <= c["timestamp"][1] for c in ch)
                    for kind, (b, rr, hh) in match(tags(chunk[i]["ref"]), tags(r["text"])).items():
                        both += b; ref += rr; hyp += hh
                        kinds[kind] += hh
        out[name] = {"tags_in_the_rows": ref, "tags_written": hyp, "in_both": both,
                     "recall": round(both / max(ref, 1), 3), "precision": round(both / max(hyp, 1), 3),
                     "written_by_kind": dict(kinds.most_common())}
        if ts:
            out[name]["rows_with_timed_segments"] = timed
        print(name, json.dumps(out[name]), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")
    ok = out["suppress_tokens"] is None and all(out[n]["recall"] >= a.floor for n, _, _ in runs)
    ok = ok and (not a.timestamps or out["with_timestamps"]["rows_with_timed_segments"] >= 0.9 * len(items))
    print("STT_CHECK_OK" if ok else "STT_CHECK_FAILED")
    raise SystemExit(0 if ok else 1)


def throttle(rate: float, chunk: int = 1 << 16):
    """Every TLS write in this process at no more than `rate` bytes a second (as scripts/hf_dataset_upload.py)."""
    import ssl
    import threading
    import time
    sendall, lock, due = ssl.SSLSocket.sendall, threading.Lock(), [0.0]

    def paced(self, data, flags=0):
        view = memoryview(data).cast("B")
        for k in range(0, len(view), chunk):
            part = view[k:k + chunk]
            with lock:
                now = time.monotonic()
                wait = due[0] - now
                due[0] = max(due[0], now) + len(part) / rate
            if wait > 0:
                time.sleep(wait)
            sendall(self, part, flags)
    ssl.SSLSocket.sendall = paced


def push(a):
    if a.rate_mb:
        os.environ["HF_HUB_DISABLE_XET"] = "1"              # read when huggingface_hub is imported, so before it
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        throttle(a.rate_mb * 1e6)
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="model", exist_ok=True, private=True)
    info = api.upload_folder(repo_id=a.repo, folder_path=str(a.out), repo_type="model", commit_message=a.message,
                             allow_patterns=["*.json", "*.txt", "*.safetensors", "README.md", "figures/*", "results/*"])
    print("pushed", a.repo, info.oid)


def fallback(a):
    """The card's second snippet, through the pipeline: clips of a language the model did not train on, decoded
    greedily and with the temperature fallback, and the answers that are a loop under each."""
    import torch
    from transformers import pipeline

    from roundtrip.stt_bench import clips
    from roundtrip.stt_loops import looped

    data = clips(a.lang, a.clips)
    asr = pipeline("automatic-speech-recognition", str(a.model), torch_dtype=torch.bfloat16, device="cuda")
    out = {"model": str(a.model), "language": a.lang, "clips": len(data)}
    for name, kw in (("greedy", {}), ("fallback", {"temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                                                   "compression_ratio_threshold": 1.35})):
        torch.manual_seed(0)
        res = asr([{"raw": x[:480000], "sampling_rate": 16000} for x, _ in data], batch_size=16,
                  generate_kwargs={"language": a.lang, "task": "transcribe", **kw})
        out[name] = {"looped_clips": sum(looped(r["text"]) for r in res)}
        print(name, json.dumps(out[name]), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")
    ok = out["fallback"]["looped_clips"] * 4 <= out["greedy"]["looped_clips"]
    print("STT_FALLBACK_OK" if ok else "STT_FALLBACK_FAILED")
    raise SystemExit(0 if ok else 1)


def card(a):
    """A new card, its charts and the result files into a repository that exists, in one commit. No weight is sent."""
    if a.rate_mb:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        throttle(a.rate_mb * 1e6)
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    files = [("README.md", a.card / "README.md")]
    files += [(f"figures/{f.name}", f) for f in sorted((a.card / "figures").glob("*.png"))]
    files += [(f"results/{name}", a.results / name)
              for name in (importlib.import_module(a.card_module).RESULTS if a.card_module else RESULTS)]
    info = api.create_commit(a.repo, [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(f)) for k, f in files],
                             commit_message=a.message, repo_type="model")
    print("card pushed", a.repo, info.oid, [k for k, _ in files])


def public(a):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.update_repo_settings(a.repo, private=False)
    print(a.repo, "is public at", api.model_info(a.repo).sha)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ckpt", type=Path, required=True); b.add_argument("--card", type=Path, required=True)
    b.add_argument("--results", type=Path, required=True); b.add_argument("--out", type=Path, required=True)
    b.add_argument("--card-module", default=None, help="another card's module, for its RESULTS (roundtrip.expr_card)")
    c = sub.add_parser("check")
    c.add_argument("--model", required=True); c.add_argument("--rt", type=Path, required=True)
    c.add_argument("--rows", type=int, default=96); c.add_argument("--floor", type=float, default=0.6)
    c.add_argument("--out", type=Path, default=None)
    c.add_argument("--timestamps", action="store_true", help="also ask for timestamps and count the timed answers")
    p = sub.add_parser("push")
    p.add_argument("--out", type=Path, required=True); p.add_argument("--repo", required=True)
    p.add_argument("--message", default="The tag-writing Whisper, its card and results")
    p.add_argument("--rate-mb", type=float, default=None, help="upload at no more than this many MB a second")
    q = sub.add_parser("public")
    q.add_argument("--repo", required=True)
    f = sub.add_parser("fallback")
    f.add_argument("--model", required=True); f.add_argument("--lang", default="zh")
    f.add_argument("--clips", type=int, default=160); f.add_argument("--out", type=Path, default=None)
    k = sub.add_parser("card")
    k.add_argument("--card", type=Path, required=True); k.add_argument("--results", type=Path, required=True)
    k.add_argument("--repo", required=True); k.add_argument("--message", default="The card, its charts and results")
    k.add_argument("--rate-mb", type=float, default=None)
    k.add_argument("--card-module", default=None)
    a = ap.parse_args()
    {"build": build, "check": check, "push": push, "public": public, "fallback": fallback, "card": card}[a.cmd](a)


if __name__ == "__main__":
    main()
