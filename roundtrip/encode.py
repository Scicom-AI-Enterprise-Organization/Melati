#!/usr/bin/env python3
"""NeuCodec speech tokens (50 a second) for the train rows, from roundtrip/pcm.py's 16 kHz files. RUNS ON GPUs.

    python -m roundtrip.encode --rt $MELATI_DATA/roundtrip --gpus 3,4,5,6,7 --per-gpu 3 [--shards 0:100]

Writes <rt>/codes/<shard>.parquet: id, codes (uint16, one a 20 ms frame). One row at a time: NeuCodec's encoder
attends over the clip, so padding a batch would change the codes. A shard already written is skipped. --shards takes
a range of the shards (sorted by name), so several boxes holding a copy of pcm/ can share the work.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path


def worker(rank, slots, rt, wanted, lo, hi):
    gpu = slots[rank]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from neucodec import NeuCodec

    torch.set_grad_enabled(False)
    codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().cuda()
    pcm, out = rt / "pcm", rt / "codes"
    names = sorted(p.stem for p in (rt / "pcm").glob("*.json"))[lo:hi][rank::len(slots)]
    for name in names:
        dst = out / f"{name}.parquet"
        if dst.exists():
            continue
        idx = json.load(open(pcm / f"{name}.json"))
        data = np.memmap(pcm / f"{name}.bin", dtype=np.int16, mode="r")
        ids, codes, t0 = [], [], time.time()
        for rid, off, n in zip(idx["ids"], idx["offsets"], idx["lengths"]):
            if rid not in wanted:
                continue
            x = torch.from_numpy(data[off:off + n].astype(np.float32) / 32768.0)[None, None]   # it moves it to the GPU
            c = codec.encode_code(x)[0, 0].cpu().numpy().astype(np.uint16)
            ids.append(rid); codes.append(c)
        t = pa.table({"id": ids, "codes": pa.array([c.tolist() for c in codes], type=pa.list_(pa.uint16()))})
        pq.write_table(t, out / f"{name}.parquet.part")
        os.rename(out / f"{name}.parquet.part", dst)
        secs = sum(len(c) for c in codes) / 50
        print(f"gpu{gpu} {name} {len(ids)} rows {secs / 3600:.2f} h in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--split", default="train")
    ap.add_argument("--shards", default="0:100000")
    args = ap.parse_args()
    import pyarrow.parquet as pq

    meta = pq.read_table(args.rt / "meta.parquet", columns=["id", "split"]).to_pydict()
    wanted = {i for i, s in zip(meta["id"], meta["split"]) if s == args.split}
    (args.rt / "codes").mkdir(exist_ok=True)
    lo, hi = (int(x) for x in args.shards.split(":"))
    slots = [int(g) for g in args.gpus.split(",") for _ in range(args.per_gpu)]
    mp.set_start_method("spawn")
    procs = [mp.Process(target=worker, args=(r, slots, args.rt, wanted, lo, hi)) for r in range(len(slots))]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode]
    print("ENCODE_DONE" if not bad else f"ENCODE_FAILED {bad}")
