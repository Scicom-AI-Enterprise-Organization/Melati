#!/usr/bin/env python3
"""Melati on whole YODAS2 videos beside Emilia's released clips of the same videos, per language. CPU, no audio.

    python scripts/yodas_compare.py --yodas $MELATI_DATA/yodas_ml/run \
        --emilia-run $MELATI_DATA/emilia_ml/pilot --emilia-run $MELATI_DATA/emilia_ml/rest \
        [--emilia2 <compare_emilia.py output>] --out results/multilingual/uncut.json

--yodas is the run folder of scripts/yodas_sources.py's videos (hf/data and hf/conversations from
build_hf_dataset.py, yodas.jsonl). --emilia-run are the runs of Emilia-YODAS clips (emilia.jsonl, hf/data), of
which only the clips of these videos are read. Melati tagged both, so the tags per hour compare what each source
holds under the same tagger: whole videos cut by Melati, or the clips Emilia-Pipe released. Emilia's clips here are
the ones in the tars we took, not every clip of a video, so their hours are not a yield. --emilia2 adds
compare_emilia.py's measurements of Emilia2-Pipe and Melati on the same videos. No transcript is written out.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roundtrip.tags import tags  # noqa: E402

KINDS = ("laughs", "breathes", "coughs", "sniffs", "clears throat", "sighs", "gasps", "happy", "angry", "sad",
         "surprised", "fearful")


def rows_of(folder: Path, want: set, cols=("recording", "duration", "tagged_text")) -> dict:
    by = defaultdict(list)
    for p in sorted(folder.glob("train-*.parquet")):
        for r in pq.read_table(p, columns=list(cols)).to_pylist():
            if r["recording"] in want:
                by[r["recording"]].append(r)
    return by


def per_hour(rows: list) -> dict:
    h = sum(r["duration"] for r in rows) / 3600
    c = Counter()
    for r in rows:
        c.update(tags(r["tagged_text"]))
    return {k: round(c[k] / h, 1) if h else None for k in KINDS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yodas", type=Path, required=True)
    ap.add_argument("--emilia-run", type=Path, action="append", required=True)
    ap.add_argument("--emilia2", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    vids = [json.loads(line) for line in open(a.yodas / "yodas.jsonl")]
    rec_ids = {v["id"] for v in vids}
    seg = rows_of(a.yodas / "hf" / "data", rec_ids)
    conv = rows_of(a.yodas / "hf" / "conversations", rec_ids, cols=("recording", "duration", "n_speakers", "n_overlaps"))
    em_ids = {c for v in vids for c in v["emilia_clips"]}
    em = {}
    for run in a.emilia_run:
        for k, v in rows_of(run / "hf" / "data", em_ids).items():
            em[k] = v
    out = {}
    for lang in sorted({v["language"] for v in vids}):
        vs = [v for v in vids if v["language"] == lang]
        vh = sum(v["duration"] or 0 for v in vs) / 3600
        m = [r for v in vs for r in seg.get(v["id"], [])]
        cv = [r for v in vs for r in conv.get(v["id"], [])]
        e = [r for v in vs for c in v["emilia_clips"] for r in em.get(c, [])]
        mh = sum(r["duration"] for r in m) / 3600
        out[lang] = {
            "videos": len(vs), "video_hours": round(vh, 2),
            "melati": {"rows": len(m), "hours": round(mh, 2), "share_of_video": round(mh / vh, 4) if vh else None,
                       "tags_per_hour": per_hour(m),
                       "conversation_rows": len(cv), "conversation_hours": round(sum(r["duration"] for r in cv) / 3600, 2),
                       "conversation_multi_speaker": round(sum(r["n_speakers"] >= 2 for r in cv) / len(cv), 4) if cv else None,
                       "overlaps": sum(r["n_overlaps"] for r in cv)},
            "emilia_released": {"clips": sum(len(v["emilia_clips"]) for v in vs),
                                "rows": len(e), "hours": round(sum(r["duration"] for r in e) / 3600, 2),
                                "tags_per_hour": per_hour(e)}}
        o = out[lang]
        print(f"{lang}: {o['videos']} videos {o['video_hours']} h | Melati {o['melati']['hours']} h "
              f"({o['melati']['share_of_video']}), laughs/h {o['melati']['tags_per_hour']['laughs']}, "
              f"conv rows {o['melati']['conversation_rows']} | Emilia clips {o['emilia_released']['hours']} h, "
              f"laughs/h {o['emilia_released']['tags_per_hour']['laughs']}")
    if a.emilia2:
        out["_emilia2_compare"] = json.loads(a.emilia2.read_text())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("YODAS_COMPARE_DONE")


if __name__ == "__main__":
    main()
