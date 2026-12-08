#!/usr/bin/env python3
"""Transcribe a clip with Melati's tags written inline: emotion spans, sounds, speed and loudness. One GPU.

    pip install torch transformers soundfile
    python examples/transcribe_with_tags.py clip.wav --language ms
    python examples/transcribe_with_tags.py clip.wav --language zh       # any other language: see --fallback

The model is Scicom-intl/Melati-Tags-Whisper-Large-V3. It writes, for example:

    <happy>okay so [laughs] kita mula dengan</happy> [breathes] soalan pertama

Clips of up to 30 s, as it was trained on.
"""
import argparse

import torch
from transformers import pipeline

ap = argparse.ArgumentParser()
ap.add_argument("audio", nargs="+")
ap.add_argument("--language", default="ms", help="ms, en, ... (Whisper's codes)")
ap.add_argument("--fallback", action="store_true",
                help="decode again at a higher temperature when an answer repeats itself; on by default outside ms and en")
a = ap.parse_args()

asr = pipeline("automatic-speech-recognition", "Scicom-intl/Melati-Tags-Whisper-Large-V3",
               torch_dtype=torch.bfloat16, device="cuda" if torch.cuda.is_available() else "cpu")
kw = {"language": a.language, "task": "transcribe"}
if a.fallback or a.language not in ("ms", "en"):
    kw.update(temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=1.35)
for path in a.audio:
    print(path, "\t", asr(path, generate_kwargs=kw)["text"].strip())
