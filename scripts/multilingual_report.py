#!/usr/bin/env python3
"""Melati on Emilia's clips, language by language. CPU, no audio.

    python scripts/multilingual_report.py --run $MELATI_DATA/emilia_ml/pilot --out results/multilingual/pilot.json

Reads the run's packed rows (hf/data/*.parquet), its source list and emilia.jsonl (scripts/emilia_sources.py: each
clip's language and transcript from Emilia-Pipe). Per language of the clip: clips, clips with a row, hours of rows,
the language Melati's recogniser wrote, the character error rate between Melati's text and Emilia's for the same clip
(two machine transcripts, so a measure of agreement, not of accuracy), the median alignment score, and tags an hour
of rows by kind. No transcript is written out.
"""
import argparse
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roundtrip.tags import tags  # noqa: E402


def norm(text: str) -> str:
    """Lower case, no punctuation, no spaces: the characters both transcripts are compared on."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"<[^>]+>|\[[^\]]+\]", "", t)
    return "".join(ch for ch in t if ch.isalnum())


def edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    em = {r["id"]: r for r in map(json.loads, open(a.run / "emilia.jsonl"))}
    cols = ["id", "recording", "language", "text", "tagged_text", "duration", "align_score", "start"]
    rows = defaultdict(list)
    for p in sorted((a.run / "hf" / "data").glob("train-*.parquet")):
        t = pq.read_table(p, columns=cols).to_pylist()
        for r in t:
            rows[r["recording"]].append(r)
    out = {}
    by_lang = defaultdict(list)
    for cid, m in em.items():
        by_lang[(m.get("language") or "?").lower()].append(cid)
    for lang, cids in sorted(by_lang.items()):
        n_rows = secs = clip_s = 0
        wrote, kinds, align = Counter(), Counter(), []
        err = ref = 0
        with_row = 0
        for cid in cids:
            clip_s += em[cid].get("duration") or 0.0
            rs = sorted(rows.get(cid, []), key=lambda r: r["start"])
            if not rs:
                continue
            with_row += 1
            n_rows += len(rs)
            for r in rs:
                secs += r["duration"]
                wrote[r["language"]] += 1
                kinds.update(tags(r["tagged_text"]))
                if r["align_score"] is not None:
                    align.append(r["align_score"])
            hyp, gold = norm(" ".join(r["text"] for r in rs)), norm(em[cid].get("text"))
            if gold:
                err += edits(hyp, gold)
                ref += len(gold)
        h = secs / 3600
        out[lang] = {"clips": len(cids), "clip_hours": round(clip_s / 3600, 2), "clips_with_rows": with_row,
                     "rows": n_rows, "row_hours": round(h, 2),
                     "kept_share": round(secs / clip_s, 4) if clip_s else None,
                     "language_written": dict(wrote.most_common()),
                     "cer_vs_emilia": round(err / ref, 4) if ref else None,
                     "align_median": round(statistics.median(align), 4) if align else None,
                     "tags_per_hour": {k: round(v / h, 1) for k, v in kinds.most_common()} if h else {}}
        o = out[lang]
        print(f"{lang}: {with_row}/{len(cids)} clips, {o['row_hours']} h ({o['kept_share']}), "
              f"cer vs Emilia {o['cer_vs_emilia']}, align {o['align_median']}, wrote {dict(wrote.most_common(3))}")
        print("   per hour:", dict(list(o["tags_per_hour"].items())[:10]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("MULTILINGUAL_REPORT_DONE")


if __name__ == "__main__":
    main()
