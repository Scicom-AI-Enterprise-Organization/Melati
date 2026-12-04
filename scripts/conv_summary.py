#!/usr/bin/env python3
"""The conversation rows of a packed release as one aggregate file for results/: the card's numbers without its
example row or any word of a transcript, the run's time by stage, and the same recordings under other export
settings (scripts/conv_peek.py --out, one file a setting). RUNS ON THE BOX.

    python scripts/conv_summary.py --hf $MELATI_DATA/conv/hf --timing $MELATI_DATA/conv/timing.jsonl \
        --peek $MELATI_DATA/conv/peek/*.json --out $MELATI_DATA/results/conversations/sample.json
"""
import argparse
import json
from pathlib import Path

TEXT = ("examples", "added_turn_words")                    # a real recording's words: never in results/


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--timing", type=Path, default=None)
    ap.add_argument("--peek", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    st = json.loads((args.hf / "stats.json").read_text())
    out = {"segments": {k: st.get(k) for k in ("segments", "hours", "speakers", "release_recordings", "source_recordings")},
           "segment_duration_s": st.get("duration_s"),
           "conversations": {k: v for k, v in (st.get("conversations") or {}).items() if k not in TEXT}}
    if args.timing and args.timing.exists():
        passes = [json.loads(line) for line in args.timing.open() if line.strip()]
        stage = {}
        for p in passes:
            for k, v in (p.get("stage_seconds") or {}).items():
                stage[k] = round(stage.get(k, 0.0) + v, 1)
        out["run"] = {"passes": len(passes), "wall_s": round(sum(p.get("wall_s", 0) for p in passes), 1),
                      "done": sum(p.get("done", 0) for p in passes), "failed_last": passes[-1].get("failed") if passes else None,
                      "stage_seconds": stage}
    out["settings"] = {p.stem: json.loads(p.read_text()) for p in sorted(args.peek)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    c = out["conversations"]
    print(f"[conv_summary] {c.get('rows', 0):,} rows, {c.get('hours', 0)} h, {len(out['settings'])} settings -> {args.out}")


if __name__ == "__main__":
    main()
