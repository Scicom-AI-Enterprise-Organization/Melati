#!/usr/bin/env python3
"""Do the TTS's delivery tags change the delivery? Measured on the audio itself, with no model. CPU.

    python -m roundtrip.delivery_check --rt $MELATI_DATA/roundtrip3 --tagged ft_tagged --plain ft_plain \
        [--inserted ft_inserted_r3] --out $MELATI_DATA/roundtrip3/eval/delivery.json

An STT cannot check speed or loudness: Whisper writes words, and its features are normalised to each clip's own
maximum, so how loud a clip is never reaches it. Both are measurable directly. For every row spoken twice, tagged and
with every tag removed (same text, same voice), this measures:
- speaking rate: syllables (melati.gaps.syllables over the words) per second of speech, speech being the 20 ms frames
  within 30 dB of the clip's 95th-percentile frame;
- loudness: mean power (dB) of the loudest half of those frames, as roundtrip/prosody.py measures the training rows.
and reports, per tag kind in the row, the paired difference tagged minus plain (median, and the share of rows where
it goes the tag's way), beside rows with no delivery tag as the control. --inserted gives the same measures per
inserted kind (different texts per kind, so medians only).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from melati.gaps import syllables
from roundtrip.tags import tags, words

WAY = {"fast": ("rate", 1), "slow": ("rate", -1), "loud": ("loud", 1), "soft": ("loud", -1),
       "shout": ("loud", 1), "whisper": ("loud", -1)}


def measure(path, text):
    y, sr = sf.read(path, dtype="float32")
    hop = int(0.02 * sr)
    n = len(y) // hop
    if n < 5:
        return None
    p = (y[:n * hop].reshape(n, hop) ** 2).mean(1)
    db = 10 * np.log10(p + 1e-10)
    speech = db > np.percentile(db, 95) - 30
    s = speech.sum() * 0.02
    if s < 0.5:
        return None
    sp = np.sort(p[speech])
    loud = 10 * np.log10(sp[len(sp) // 2:].mean() + 1e-10)
    syl = sum(syllables(w) for w in words(text).split())
    return {"rate": syl / s, "loud": float(loud)}


def load(rt, name):
    d = rt / "gen" / name
    out = {}
    for line in open(d / "tokens.jsonl"):
        r = json.loads(line)
        f = d / "wav" / f"{r['id']}.wav"
        if f.exists():
            m = measure(f, r["text"])
            if m:
                out[r["id"]] = dict(m, tagged_text=r["tagged_text"])
    return out


def summary(vals, way=0):
    v = np.array(vals)
    if not len(v):
        return None
    out = {"rows": int(len(v)), "median": round(float(np.median(v)), 3), "mean": round(float(v.mean()), 3)}
    if way:
        out["share_the_tags_way"] = round(float(((v * way) > 0).mean()), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--tagged", required=True)
    ap.add_argument("--plain", required=True)
    ap.add_argument("--inserted", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tg, pl = load(a.rt, a.tagged), load(a.rt, a.plain)
    both = sorted(set(tg) & set(pl))
    res = {"paired_rows": len(both), "paired": {}, "inserted": {}}
    groups = {k: [] for k in WAY}
    groups["no delivery tag"] = []
    for i in both:
        kinds = set(tags(tg[i]["tagged_text"]))
        hit = [k for k in WAY if k in kinds]
        for k in hit or ["no delivery tag"]:
            groups[k].append(i)
    for k, ids in groups.items():
        if not ids:
            continue
        res["paired"][k] = {}
        for m in ("rate", "loud"):
            way = WAY[k][1] if k in WAY and WAY[k][0] == m else 0
            res["paired"][k][m] = summary([tg[i][m] - pl[i][m] for i in ids], way)
    for name in a.inserted:
        rows = load(a.rt, name)
        by = {}
        for i, r in rows.items():
            by.setdefault(i.split("~")[-1], []).append(r)
        res["inserted"][name] = {k: {m: summary([r[m] for r in v]) for m in ("rate", "loud")}
                                 for k, v in sorted(by.items())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"paired rows: {len(both)}")
    for k, v in res["paired"].items():
        r, lo = v["rate"], v["loud"]
        print(f"{k:16s} n={r['rows']:4d}  rate diff {r['median']:+.2f} syl/s ({r.get('share_the_tags_way', '-')})  "
              f"loud diff {lo['median']:+.2f} dB ({lo.get('share_the_tags_way', '-')})")
    for name, by in res["inserted"].items():
        print(f"== {name}")
        for k, v in by.items():
            print(f"  {k:14s} n={v['rate']['rows']:3d} rate {v['rate']['median']:.2f}  loud {v['loud']['median']:.1f}")
    print("DELIVERY_CHECK_DONE")


if __name__ == "__main__":
    main()
