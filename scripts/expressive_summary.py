#!/usr/bin/env python3
"""A run's stats.json as an aggregate for results/: the source named, no example rows. CPU.

    python scripts/expressive_summary.py --stats <run>/hf/stats.json --source malaysia-ai/malay-classic-youtube \\
        --timing <run>/timing.jsonl --out results/expressive/classic.json

build_hf_dataset.py's stats hold example rows with their text (segments and conversations); a source under another licence keeps its text out
of results/. The run's timing lines (recordings, hours of audio, wall time, seconds a stage) go in as `run`.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--stats", type=Path, required=True)
ap.add_argument("--source", required=True)
ap.add_argument("--timing", type=Path, default=None)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()


def strip(v):
    """Without any `examples` list, at any depth (segment rows and conversation rows both carry one)."""
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k != "examples"}
    return [strip(x) for x in v] if isinstance(v, list) else v


s = strip(json.loads(a.stats.read_text()))
s["source"] = a.source
if a.timing and a.timing.exists():
    s["run"] = [json.loads(x) for x in a.timing.read_text().splitlines() if x.strip()]
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(s, indent=1))
print(a.out, s["segments"], "rows", s["hours"], "h")
