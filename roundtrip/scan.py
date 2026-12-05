#!/usr/bin/env python3
"""How often each candidate tag would fire over a whole run, at several thresholds. CPU, no model.

    python -m roundtrip.scan --work $MELATI_DATA/pack/work --out scan.json [--procs 64]

Every signal the pipeline already stored per segment, beyond what the export writes now:
- audioset.jsonl: the AudioSet frame taggers' 16 vocal classes at 10 fps (events: runs of 2 frames or more);
- tags.jsonl nv_gaps: the gap head's distribution over each word-gap candidate (the class it ranks first, at p);
- tags.jsonl emotion: the seven models' phrase probabilities averaged (the label ranked first, at p; disgusted too);
- tags.jsonl rate: fast and slow spans (melati.gaps.rate_spans), which the export leaves off;
- align.jsonl: silences between two words, by length.
Writes counts and rates an hour: the starting point for the candidate thresholds the round trip then checks.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

AS_LEVELS = (0.1, 0.15, 0.2, 0.3, 0.5, 0.7)
GAP_LEVELS = (0.3, 0.5, 0.7, 0.9)
EMO_LEVELS = (0.3, 0.4, 0.5, 0.6, 0.7)
PAUSE_LEVELS = (0.3, 0.5, 0.75, 1.0, 1.5)
EMO_MODELS = ("h_whisper", "h_whisper_ft", "h_w2vbert", "h_wavlm", "h_e2v", "meralion", "e2v")


def events(p, t):
    from melati.nv_frames import events as ev
    return len(ev(p, t))


def jl(p):
    return [json.loads(x) for x in open(p)] if p.exists() else []


def one(d: str):
    from melati.emotion import LABELS

    d = Path(d)
    c = Counter()
    segs = jl(d / "segments.jsonl")
    c["segments"] = len(segs)
    c["seconds"] = sum(s["end"] - s["start"] for s in segs)
    for r in jl(d / "audioset.jsonl"):
        for k, v in r.items():
            if isinstance(v, list) and v and isinstance(v[0], (int, float)):
                a = np.asarray(v, np.float32)
                for t in AS_LEVELS:
                    n = events(a, t)
                    c[f"audioset/{k}/{t}"] += n
                    c[f"audioset_segs/{k}/{t}"] += n > 0
    for r in jl(d / "tags.jsonl"):
        for g in r.get("nv_gaps") or []:
            dist = g.get("dist") or {}
            if g.get("by") != "heads" or not dist:
                continue
            k = max(dist, key=dist.get)
            for t in GAP_LEVELS:
                c[f"gap/{k}/{t}"] += dist[k] >= t
        emo = r.get("emotion") or {}
        ms = [m for m in EMO_MODELS if m in emo]
        if len(ms) == len(EMO_MODELS):
            base = {}
            for m in ms:
                for ph in emo[m]["phrases"]:
                    base.setdefault(tuple(ph[:2]), []).append(ph[4])
            for v in base.values():
                if len(v) != len(ms):
                    continue
                p = np.mean(v, 0)
                k = int(np.argmax(p))
                c["phrases"] += 1
                for t in EMO_LEVELS:
                    c[f"emotion/{LABELS[k]}/{t}"] += p[k] >= t
                # the second label, for a mixed phrase: how often a non-neutral label sits at 0.3 or more under neutral
                if LABELS[k] == "neutral":
                    for j in np.argsort(p)[::-1][1:2]:
                        if p[j] >= 0.3:
                            c[f"emotion_under_neutral/{LABELS[j]}/0.3"] += 1
        for lab, f, l in r.get("rate") or []:
            c[f"rate/{lab}"] += 1
    for r in jl(d / "align.jsonl"):
        w = r.get("words") or []
        for a, b in zip(w, w[1:]):
            gap = b["s"] - a["e"]
            for t in PAUSE_LEVELS:
                c[f"pause/{t}"] += gap >= t
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dirs = sorted(str(p) for p in a.work.iterdir() if (p / "align.jsonl").exists())
    if a.limit:
        dirs = dirs[:a.limit]
    tot = Counter()
    with ProcessPoolExecutor(a.procs) as ex:
        for k, c in enumerate(ex.map(one, dirs, chunksize=16), 1):
            tot.update(c)
            if k % 2000 == 0:
                print(f"{k}/{len(dirs)}", flush=True)
    hours = tot["seconds"] / 3600
    out = {"recordings": len(dirs), "segments": int(tot["segments"]), "hours": round(hours, 1), "phrases": int(tot["phrases"]),
           "counts": {k: int(v) for k, v in sorted(tot.items()) if "/" in k},
           "per_hour": {k: round(float(v) / hours, 2) for k, v in sorted(tot.items()) if "/" in k}}
    a.out.write_text(json.dumps(out, indent=1))
    print(f"{len(dirs)} recordings, {hours:.0f} h -> {a.out}")
    print("SCAN_DONE")


if __name__ == "__main__":
    main()
