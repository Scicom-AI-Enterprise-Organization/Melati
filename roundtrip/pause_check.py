#!/usr/bin/env python3
"""Does `[pause]` make a pause? Measured on the audio itself, with no model. CPU.

    python -m roundtrip.pause_check --rt $MELATI_DATA/roundtrip6 --pair nv_tagged:nv_plain --pair x4nv_tagged:x4nv_plain \\
        --out results/roundtrip/pause_round6.json

The round trip's Whisper is a poor judge of a pause: a pause is silence, and nothing in the decoder's text marks how
long a silence was. So, as roundtrip/delivery_check.py does for speed and loudness, every row spoken twice (tagged,
and with every tag removed: same text, same voice) is measured directly. In 20 ms frames, speech is a frame within
30 dB of the clip's 95th-percentile frame (delivery_check's rule); between the first and the last speech frame:

    longest   the longest run of frames that are not speech (s)
    silence   all of them (s)

Reported per pair: the rows asking a pause and, as the control, the rows asking none, each with the median of tagged
minus plain and the share of rows where tagged is the longer. The recorded rows give the same two measures for rows
whose label holds a pause and rows whose label does not (unpaired: medians only), to say what a labelled pause is.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from roundtrip.tags import tags

HOP = 0.02


def gaps(y, sr):
    hop = int(HOP * sr)
    n = len(y) // hop
    if n < 10:
        return None
    db = 10 * np.log10((y[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10)
    speech = db > np.percentile(db, 95) - 30
    idx = np.flatnonzero(speech)
    if len(idx) < 25:
        return None
    inner = ~speech[idx[0]:idx[-1] + 1]
    longest = run = 0
    for s in inner:
        run = run + 1 if s else 0
        longest = max(longest, run)
    return {"longest": longest * HOP, "silence": float(inner.sum()) * HOP}


def load_gen(rt, name):
    d = rt / "gen" / name
    out = {}
    for line in open(d / "tokens.jsonl"):
        r = json.loads(line)
        f = d / "wav" / f"{r['id']}.wav"
        if f.exists():
            y, sr = sf.read(f, dtype="float32")
            g = gaps(y, sr)
            if g:
                out[r["id"]] = dict(g, asked="pause" in tags(r["tagged_text"]))
    return out


def load_real(rt):
    import pyarrow.parquet as pq
    want = {json.loads(x)["id"] for x in open(rt / "roundtrip.jsonl")}
    meta = {r["id"]: r["tagged_text"] for r in pq.read_table(rt / "meta.parquet", columns=["id", "tagged_text"]).to_pylist()
            if r["id"] in want}
    out = {}
    for j in sorted((rt / "pcm").glob("*.json")):
        ix = json.load(open(j))
        mm = None
        for rid, off, n in zip(ix["ids"], ix["offsets"], ix["lengths"]):
            if rid in meta:
                mm = np.memmap(rt / "pcm" / f"{j.stem}.bin", dtype=np.int16, mode="r") if mm is None else mm
                g = gaps(mm[off:off + n].astype(np.float32) / 32768, 16000)
                if g:
                    out[rid] = dict(g, asked="pause" in tags(meta[rid]))
    return out


def med(v):
    return round(float(np.median(v)), 3) if len(v) else None


def unpaired(rows):
    res = {}
    for name, flag in (("asked", True), ("not_asked", False)):
        v = [r for r in rows.values() if r["asked"] == flag]
        res[name] = {"rows": len(v), "longest_median": med([r["longest"] for r in v]),
                     "silence_median": med([r["silence"] for r in v])}
    return res


def paired(tg, pl):
    res = {}
    both = sorted(set(tg) & set(pl))
    for name, flag in (("asked", True), ("not_asked", False)):
        ids = [i for i in both if tg[i]["asked"] == flag]
        res[name] = {"rows": len(ids)}
        for m in ("longest", "silence"):
            d = np.array([tg[i][m] - pl[i][m] for i in ids])
            res[name][m] = {"tagged_median": med([tg[i][m] for i in ids]), "plain_median": med([pl[i][m] for i in ids]),
                            "diff_median": med(d), "tagged_longer": round(float((d > 0).mean()), 3) if len(d) else None}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--pair", action="append", required=True, help="<tagged generation>:<plain generation>")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = {"speech_db_under_p95": 30, "real": unpaired(load_real(a.rt)), "pairs": {}}
    for p in a.pair:
        t, q = p.split(":")
        out["pairs"][p] = paired(load_gen(a.rt, t), load_gen(a.rt, q))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("real", json.dumps(out["real"]))
    for p, v in out["pairs"].items():
        for n in ("asked", "not_asked"):
            lo = v[n]["longest"]
            print(f"{p:24s} {n:9s} n={v[n]['rows']:4d} longest tagged {lo['tagged_median']} plain {lo['plain_median']} "
                  f"diff {lo['diff_median']} tagged longer {lo['tagged_longer']}")
    print("PAUSE_CHECK_DONE")


if __name__ == "__main__":
    main()
