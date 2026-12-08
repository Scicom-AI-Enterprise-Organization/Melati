#!/usr/bin/env python3
"""NeuCodec tokens back to audio: <rt>/gen/<name>/tokens.jsonl to <rt>/gen/<name>/wav/<id>.wav (24 kHz). RUNS ON A GPU.

    python -m roundtrip.decode --rt $MELATI_DATA/roundtrip --name ft_tagged
"""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from neucodec import NeuCodec

ap = argparse.ArgumentParser()
ap.add_argument("--rt", type=Path, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--sr", type=int, default=24000, help="write at this rate (16000 for the judges, a third of the disk)")
args = ap.parse_args()
torch.set_grad_enabled(False)
codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().cuda()
d = args.rt / "gen" / args.name
(d / "wav").mkdir(exist_ok=True)
n = 0
for line in open(d / "tokens.jsonl"):
    r = json.loads(line)
    if not r["codes"]:
        continue
    y = codec.decode_code(torch.tensor(r["codes"])[None, None].cuda())[0, 0].float().cpu().numpy()
    if args.sr != 24000:
        import soxr
        y = soxr.resample(y, 24000, args.sr)
    sf.write(d / "wav" / f"{r['id']}.wav", y, args.sr)
    n += 1
print(f"{n} files")
print("DECODE_DONE")
