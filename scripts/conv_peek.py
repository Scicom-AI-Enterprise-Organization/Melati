#!/usr/bin/env python3
"""What the conv stage wrote for the recordings of a work folder, in numbers: the pieces by kind and by why they are
or are not written, the gaps searched and what the heads found there, and the conversation rows the export would
make. No audio is read. RUNS ON THE BOX.

    python scripts/conv_peek.py --work $MELATI_DATA/conv/work --sources $MELATI_DATA/conv/sources.jsonl [--show 2]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from melati import conversation as C
    from melati.pipeline import conversation_rows, export_rows
    from melati.stage_export import DEFAULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--sources", type=Path, required=True)
    ap.add_argument("--show", type=int, default=0, help="print this many rows' tagged text")
    ap.add_argument("--min-speakers", type=int, default=1, help="--show: only rows with this many speakers")
    ap.add_argument("--max-s", type=float, default=1e9, help="--show: only rows this short")
    ap.add_argument("--set", nargs="*", default=[], help="export settings to change, key=value (JSON values)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = dict(DEFAULTS, **{k: json.loads(v) for k, v in (kv.split("=", 1) for kv in args.set)})
    kinds, why, between, n_rec, seg_h, talks, shown = Counter(), {}, Counter(), 0, 0.0, [], 0
    piece_s, in_h = Counter(), 0.0
    for rec in map(json.loads, args.sources.open()):
        d = args.work / rec["id"]
        if not (d / "conv.json").exists():
            continue
        n_rec += 1
        conv = json.loads((d / "conv.json").read_text())
        for p in conv["pieces"]:
            kinds[p["kind"]] += 1
            piece_s[p["kind"]] += p["e"] - p["s"]
        between["gaps"] += len(conv["between"])
        between["with_candidates"] += sum(bool(b.get("cands")) for b in conv["between"])
        between["candidates"] += sum(len(b.get("cands") or []) for b in conv["between"])
        between.update(f"tag:{e['kind']}/{e['src']}" for e in C.between_events(conv, cfg))
        rows = [r for r, _ in export_rows(args.work, rec, cfg, audio=False)]
        seg_h += sum(r["duration"] for r in rows) / 3600
        mine = [r for r, _ in conversation_rows(args.work, rec, cfg, seg_rows=rows, audio=False, stats=why)]
        took = {i for r in mine for i in r["segments"]}
        in_h += sum(r["duration"] for r in rows if r["id"] in took) / 3600
        talks += mine
        for r in [r for r in mine if r["n_speakers"] >= args.min_speakers and r["duration"] <= args.max_s][: max(0, args.show - shown)]:
            shown += 1
            print(f"--- {r['id']} {r['duration']:.1f} s, {r['n_speakers']} speakers, {r['n_turns']} turns\n{r['tagged_text']}\n")
    dur = np.array([r["duration"] for r in talks]) if talks else np.zeros(1)
    out = {
        "settings": {k: v for k, v in cfg.items() if k.startswith("conv_")}, "recordings": n_rec,
        "pieces": dict(kinds), "piece_hours": {k: round(v / 3600, 3) for k, v in piece_s.items()},
        "not_written": dict(sorted(why.items())), "between": dict(sorted(between.items())),
        "segment_hours": round(seg_h, 2), "rows": len(talks), "hours": round(float(dur.sum()) / 3600, 2),
        "segment_hours_in_rows": round(in_h, 2), "share_of_segment_hours": round(in_h / max(seg_h, 1e-9), 3),
        "duration_s": {str(p): round(float(np.percentile(dur, p)), 1) for p in (10, 50, 90)},
        "speakers": dict(sorted(Counter(r["n_speakers"] for r in talks).items())),
        "turns_median": float(np.median([r["n_turns"] for r in talks])) if talks else 0,
        "segments_in_rows": sum(r["n_segments"] for r in talks),
        "added_turns": sum(r["n_added_turns"] for r in talks), "overlaps": sum(r["n_overlaps"] for r in talks),
        "between_events": sum(r["n_between_events"] for r in talks), "pauses": sum(r["n_pauses"] for r in talks),
        "pause_hours": round(sum(r["pause_s"] for r in talks) / 3600, 2),
        "unwritten_hours": round(sum(r["unwritten_s"] for r in talks) / 3600, 4),
    }
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
