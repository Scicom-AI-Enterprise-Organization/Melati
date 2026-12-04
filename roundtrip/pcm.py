#!/usr/bin/env python3
"""Every segment row's audio as 16 kHz int16, one flat file a shard, for random access while training.

    python -m roundtrip.pcm --hf $MELATI_DATA/pack/hf --out $MELATI_DATA/roundtrip/pcm --workers 96

Writes <out>/<shard>.bin (the rows one after another) and <out>/<shard>.json ({"ids", "offsets", "lengths"} in
samples). Whisper and NeuCodec both read 16 kHz. A shard already written is skipped, so a re-run resumes.
"""
import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

try:
    import soxr

    def to16k(x, sr):
        return x if sr == 16000 else soxr.resample(x, sr, 16000)
except ImportError:                                    # 24 kHz to 16 kHz is 2/3
    from math import gcd

    from scipy.signal import resample_poly

    def to16k(x, sr):
        g = gcd(16000, sr)
        return x if sr == 16000 else resample_poly(x, 16000 // g, sr // g)


def one(job):
    src, out = job
    name = Path(src).stem
    if (out / f"{name}.json").exists():
        return name, 0
    pf = pq.ParquetFile(src)
    ids, offsets, lengths, pos = [], [], [], 0
    tmp = out / f"{name}.bin.part"
    with open(tmp, "wb") as f:
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["id", "audio"])
            for rid, audio in zip(t.column("id").to_pylist(), t.column("audio").to_pylist()):
                x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
                if x.ndim > 1:
                    x = x.mean(axis=1)
                y = np.clip(to16k(x, sr), -1, 1)
                y = (y * 32767).astype(np.int16)
                f.write(y.tobytes())
                ids.append(rid); offsets.append(pos); lengths.append(len(y)); pos += len(y)
    tmp.rename(out / f"{name}.bin")
    json.dump({"ids": ids, "offsets": offsets, "lengths": lengths}, open(out / f"{name}.json", "w"))
    return name, len(ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shards = sorted((args.hf / "data").glob("train-*.parquet"))
    done = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for name, n in ex.map(one, [(str(s), args.out) for s in shards]):
            done += 1
            print(f"{done}/{len(shards)} {name} {n}", flush=True)
    print("PCM_DONE")
