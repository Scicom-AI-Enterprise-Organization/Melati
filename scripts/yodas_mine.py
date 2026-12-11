#!/usr/bin/env python3
"""Mine YODAS2 for expressive videos: every 10.24 s of every video of some tars through the AudioSet tagger (v4,
Melati-AudioSet-EAT-Large at its pinned revision), counting the windows that hold each vocal sound. RUNS ON A GPU
(`.venv-sed`). scripts/yodas_select.py then picks the videos the full pipeline runs on.

    CUDA_VISIBLE_DEVICES=0 python scripts/yodas_mine.py --plan plan.json --part 0/8 --out $MELATI_DATA/yodas_mine

--plan is a JSON list of tars as `<subset>/<index>` (es100/00000123). Part i/n takes every n-th tar from the i-th.
Each tar is fetched to <out>/tmp (the next one while this one is scanned), read and deleted, so the disk holds two
tars at most. Writes <out>/mine.<i>.jsonl, a video a line: tar, video, language, seconds, windows, and for each label
of LABELS the windows at each of LEVELS or more and the sum of its probability over the windows (a count that needs no
threshold). A laugh inside 10 s of talk seldom reaches 0.3 (roundtrip/agree.py set AudioSet's laugh at
0.02), hence the low levels. <out>/done.<i>.txt lists the tars finished, so a re-run resumes.
"""
import argparse
import io
import json
import os
import sys
import tarfile
import threading
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

LABELS = ["Speech", "Music", "Singing", "Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle",
          "Crying, sobbing", "Whimper", "Wail, moan", "Sigh", "Groan", "Gasp", "Pant", "Screaming", "Shout", "Yell",
          "Bellow", "Whispering", "Cough", "Throat clearing", "Sneeze", "Sniff", "Breathing", "Humming",
          "Baby cry, infant cry", "Baby laughter", "Children shouting"]
LEVELS = (0.05, 0.1, 0.2, 0.5)


def fetch(st, tmp):
    """data/<subset>/audio/<index>.tar.gz into tmp -> its path, or None."""
    from huggingface_hub import hf_hub_download
    sub, idx = st.split("/")
    try:
        return Path(hf_hub_download("espnet/yodas2", f"data/{sub}/audio/{idx}.tar.gz", repo_type="dataset",
                                    local_dir=str(tmp)))
    except Exception as e:                                   # noqa: BLE001  (a missing or failed tar is skipped)
        print(f"[mine] fetch failed {st}: {e}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    i, n = (int(x) for x in a.part.split("/"))
    tars = json.loads(a.plan.read_text())[i::n]
    tmp = a.out / "tmp" / str(i)
    tmp.mkdir(parents=True, exist_ok=True)
    done_path = a.out / f"done.{i}.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    tars = [t for t in tars if t not in done]

    import soundfile as sf
    import torch
    import torchaudio

    from melati.pins import HUB
    from serve.sounds_server import FRAMES, SR, eat
    repo = "Scicom-intl/Melati-AudioSet-EAT-Large"
    tag, labels, _, _ = eat(repo, HUB[repo], True)
    missing = [x for x in LABELS if x not in labels]
    assert not missing, missing
    col = np.array([labels.index(x) for x in LABELS])
    win = FRAMES * SR // 100                                 # 10.24 s at 16 kHz

    nxt = {}

    def prefetch(k):
        nxt[k] = fetch(tars[k], tmp)

    th = threading.Thread(target=prefetch, args=(0,)) if tars else None
    if th:
        th.start()
    with open(a.out / f"mine.{i}.jsonl", "a") as out:
        for k, st in enumerate(tars):
            th.join()
            path = nxt.pop(k)
            if k + 1 < len(tars):
                th = threading.Thread(target=prefetch, args=(k + 1,)); th.start()
            if path is None:
                continue
            lang, videos = st.split("/")[0][:2], 0
            try:
                with tarfile.open(path) as tf:
                    for m in tf:
                        if not m.isfile() or not m.name.endswith(".wav"):
                            continue
                        x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32", always_2d=True)
                        x = torch.from_numpy(x.mean(1)).cuda()
                        if sr != SR:
                            x = torchaudio.functional.resample(x, sr, SR)
                        x = x.cpu().numpy()
                        clips = [x[s:s + win] for s in range(0, len(x), win) if len(x) - s >= 2 * SR]
                        probs = []
                        for b in range(0, len(clips), a.batch):
                            probs.extend(tag(clips[b:b + a.batch]))
                        p = np.stack(probs)[:, col] if probs else np.zeros((0, len(col)))
                        counts = {lab: [int((p[:, j] >= t).sum()) for t in LEVELS] + [round(float(p[:, j].sum()), 3)]
                                  for j, lab in enumerate(LABELS)}
                        out.write(json.dumps({"tar": st, "video": Path(m.name).stem, "language": lang,
                                              "seconds": round(len(x) / SR, 2), "windows": len(clips),
                                              "counts": counts}) + "\n")
                        videos += 1
            except (tarfile.TarError, OSError, RuntimeError) as e:
                print(f"[mine] {st}: {e}", flush=True)
            out.flush()
            path.unlink(missing_ok=True)
            with open(done_path, "a") as f:
                f.write(st + "\n")
            print(f"[mine] {i}: {st} {videos} videos ({k + 1}/{len(tars)})", flush=True)
    print("MINE_DONE")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    main()
