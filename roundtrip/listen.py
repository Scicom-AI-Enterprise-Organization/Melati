#!/usr/bin/env python3
"""One HTML page to hear the round trip: per tag kind, a few rows with the recorded clip, the fine-tuned TTS's clip,
the text it was given, and what the fine-tuned STT wrote for each. The audio is inside the page (Ogg Vorbis).

    python -m roundtrip.listen --rt $MELATI_DATA/roundtrip --stt-name ft --gen ft_tagged --out listen.html
"""
import argparse
import base64
import html
import io
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

from roundtrip.tags import KINDS, tags

ap = argparse.ArgumentParser()
ap.add_argument("--rt", type=Path, required=True)
ap.add_argument("--stt-name", required=True)
ap.add_argument("--gen", default="ft_tagged")
ap.add_argument("--per-kind", type=int, default=5)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

ev = args.rt / "eval" / args.stt_name
real = {r["id"]: r for r in map(json.loads, open(ev / "real.jsonl"))}
gen = {r["id"]: r for r in map(json.loads, open(ev / f"gen_{args.gen}.jsonl"))}
pcm = {}
for j in sorted((args.rt / "pcm").glob("*.json")):
    idx = json.load(open(j))
    for rid, off, n in zip(idx["ids"], idx["offsets"], idx["lengths"]):
        if rid in real:
            pcm[rid] = (args.rt / "pcm" / f"{j.stem}.bin", off, n)


def ogg(x, sr):
    b = io.BytesIO()
    sf.write(b, x, sr, format="OGG", subtype="VORBIS")
    return "data:audio/ogg;base64," + base64.b64encode(b.getvalue()).decode()


def mark(text):
    t = html.escape(text)
    for k in KINDS:
        t = t.replace(f"[{k}]", f"<b>[{k}]</b>").replace(f"&lt;{k}&gt;", f"<b>&lt;{k}&gt;</b>")
        t = t.replace(f"&lt;/{k}&gt;", f"<b>&lt;/{k}&gt;</b>")
    return t


rng = random.Random(0)
both = [i for i in gen if i in real]
parts = ["<!doctype html><meta charset=utf-8><title>Round trip</title><style>body{font:15px/1.5 Inter,system-ui,"
         "sans-serif;max-width:1100px;margin:auto;padding:16px}td{vertical-align:top;padding:6px;border-bottom:1px "
         "solid #ddd}b{color:#b5179e}h2{margin-top:2em}audio{width:230px}</style><h1>Round trip</h1>"
         "<p>Given: the row's tagged text, as Melati wrote it. Real: the recorded clip and what the STT wrote for it. "
         "TTS: the fine-tuned TTS speaking the given text, and what the STT wrote for that.</p>"]
for kind in KINDS + ["none"]:
    pool = [i for i in both if (tags(real[i]["ref"])[kind] if kind != "none" else not tags(real[i]["ref"]))]
    if not pool:
        continue
    parts.append(f"<h2>{kind} ({len(pool)} rows)</h2><table>")
    for i in rng.sample(pool, min(args.per_kind, len(pool))):
        p, off, n = pcm[i]
        x = np.memmap(p, dtype=np.int16, mode="r")[off:off + n].astype(np.float32) / 32768
        y, sr = sf.read(args.rt / "gen" / args.gen / "wav" / f"{i}.wav", dtype="float32")
        parts.append(f"<tr><td colspan=2><small>{i}</small><br>Given: {mark(real[i]['ref'])}</td></tr>"
                     f"<tr><td><audio controls preload=none src='{ogg(x, 16000)}'></audio><br>Real</td>"
                     f"<td>{mark(real[i]['hyp'])}</td></tr>"
                     f"<tr><td><audio controls preload=none src='{ogg(y, sr)}'></audio><br>TTS</td>"
                     f"<td>{mark(gen[i]['hyp'])}</td></tr>")
    parts.append("</table>")
args.out.write_text("".join(parts))
print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB")
