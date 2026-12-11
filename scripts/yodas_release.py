#!/usr/bin/env python3
"""Melati's rows of the mined YODAS2 videos (scripts/yodas_mine.py, scripts/yodas_select.py) as the dataset's `yodas`,
`yodas_joined` and `yodas_conversations` configurations. CPU; the shards are hard-linked as packed.

    python scripts/yodas_release.py --run $MELATI_DATA/yodas_mine/run --hf <release folder> \
        --fleurs results/multilingual/fleurs.json --fleurs results/multilingual/fleurs_new.json

--run is a run folder packed by build_hf_dataset.py --source espnet/yodas2. Its shards go to <hf>/yodas/train-*,
<hf>/yodas_joined/train-* and <hf>/yodas_conversations/train-*, and <hf>/yodas/stats.json holds what the card prints:
rows and hours of each, and per language the videos, hours, tags an hour and the transcriber's error on FLEURS. Stops
if a row id repeats, or a row names another source or no YouTube id.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.tags_by_language import count  # noqa: E402

SOURCE = "espnet/yodas2"
PARTS = {"data": "yodas", "joined": "yodas_joined", "conversations": "yodas_conversations"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--fleurs", type=Path, action="append", default=[])
    a = ap.parse_args()
    src = a.run / "hf"
    stats, videos = {"source": SOURCE, "source_licence": "CC BY 3.0"}, defaultdict(set)
    for part, config in PARTS.items():
        out = a.hf / config
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("train-*.parquet"):
            old.unlink()
        seen, secs, nbytes = set(), 0.0, 0
        shards = sorted((src / part).glob("train-*.parquet"))
        assert shards, f"{src / part}: no shard"
        for p in shards:
            rows = pq.read_table(p, columns=["id", "duration", "language", "source", "youtube_id"]).to_pylist()
            ids = {r["id"] for r in rows}
            assert len(ids) == len(rows) and not seen & ids, f"{p}: row ids repeat"
            seen |= ids
            for r in rows:
                assert r["source"] == SOURCE and r["youtube_id"], r
                secs += r["duration"]
                if part == "data":
                    videos[r["language"]].add(r["youtube_id"])
            os.link(p, out / p.name)
            nbytes += p.stat().st_size
        stats[config] = {"rows": len(seen), "hours": round(secs / 3600, 2), "shards": len(shards),
                         "gib": round(nbytes / 2 ** 30, 2)}
    packed = json.loads((src / "stats.json").read_text())
    stats["speakers"] = packed["speakers"]
    stats["yodas_joined"]["median_s"] = packed["joined"]["duration_s"]["50"]
    stats["yodas_conversations"]["median_s"] = packed["conversations"]["duration_s"]["50"]
    fleurs = {}
    for f in a.fleurs:
        fleurs.update(json.loads(f.read_text())["models"]["melati"])
    langs = count(src)
    for k, v in langs.items():
        v["videos"] = len(videos[k])
        v["fleurs"] = {x: fleurs[k][x] for x in ("unit", "error_rate")} if k in fleurs else None
    stats["languages"] = langs
    stats["videos"] = len(set().union(*videos.values()))
    (a.hf / "yodas" / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print({c: stats[c] for c in PARTS.values()}, stats["videos"], "videos,", len(langs), "languages")
    print("YODAS_RELEASE_DONE")


if __name__ == "__main__":
    main()
