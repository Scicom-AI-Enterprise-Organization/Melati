#!/usr/bin/env python3
"""Melati's rows of whole YODAS2 videos as the dataset's `yodas`, `yodas_joined` and `yodas_conversations`
configurations: videos mined for their vocal sounds (scripts/yodas_mine.py, scripts/yodas_select.py) and videos taken
as they come. CPU; the shards are hard-linked as packed.

    python scripts/yodas_release.py --pack mined=<pack>/hf --pack random=<pack>/hf --hf <release folder> \
        --fleurs results/multilingual/fleurs.json --fleurs results/multilingual/fleurs_new.json

Each --pack is a folder packed by build_hf_dataset.py --source espnet/yodas2. Its shards go to
<hf>/yodas/train-<name>-*, <hf>/yodas_joined/train-<name>-* and <hf>/yodas_conversations/train-<name>-*, and
<hf>/yodas/stats.json holds what the card prints: rows and hours of each configuration and pack, and per language the
videos, hours, tags an hour and the transcriber's error on FLEURS. Stops if a row id repeats (within or across packs),
or a row names another source or no YouTube id.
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


def merged(counts):
    """Several packs' tags_by_language.count as one: rows and hours summed, tags an hour weighted by hours."""
    out = {}
    for lang in {k for c in counts for k in c}:
        have = [c[lang] for c in counts if lang in c]
        hours = sum(v["hours"] for v in have)
        kinds = {k for v in have for k in v["per_hour"]}
        out[lang] = {"rows": sum(v["rows"] for v in have), "hours": round(hours, 2),
                     "per_hour": {k: round(sum(v["per_hour"].get(k, 0) * v["hours"] for v in have) / hours, 3)
                                  for k in kinds}}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["hours"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", action="append", required=True, help="name=folder")
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--fleurs", type=Path, action="append", default=[])
    a = ap.parse_args()
    packs = dict(x.split("=", 1) for x in a.pack)
    packs = {k: Path(v) for k, v in packs.items()}
    stats, videos = {"source": SOURCE, "source_licence": "CC BY 3.0", "packs": {}}, defaultdict(set)
    for part, config in PARTS.items():
        out = a.hf / config
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("train-*.parquet"):
            old.unlink()
        seen, secs, nbytes, nshards, durs = set(), 0.0, 0, 0, []
        for name, src in packs.items():
            shards = sorted((src / part).glob("train-*.parquet"))
            assert shards, f"{src / part}: no shard"
            mine, msecs, vids = 0, 0.0, set()
            for p in shards:
                rows = pq.read_table(p, columns=["id", "duration", "language", "source", "youtube_id"]).to_pylist()
                ids = {r["id"] for r in rows}
                assert len(ids) == len(rows) and not seen & ids, f"{p}: row ids repeat"
                seen |= ids
                for r in rows:
                    assert r["source"] == SOURCE and r["youtube_id"], r
                    msecs += r["duration"]
                    durs.append(r["duration"])
                    vids.add(r["youtube_id"])
                    if part == "data":
                        videos[r["language"]].add(r["youtube_id"])
                os.link(p, out / p.name.replace("train-", f"train-{name}-"))
                nbytes += p.stat().st_size
                mine += len(rows)
            nshards += len(shards)
            secs += msecs
            st = stats["packs"].setdefault(name, {})
            st[config] = {"rows": mine, "hours": round(msecs / 3600, 2)}
            if part == "data":
                st["videos"] = len(vids)
                st["speakers"] = json.loads((src / "stats.json").read_text())["speakers"]
        durs.sort()
        stats[config] = {"rows": len(seen), "hours": round(secs / 3600, 2), "shards": nshards,
                         "gib": round(nbytes / 2 ** 30, 2), "median_s": round(durs[len(durs) // 2], 2)}
    stats["speakers"] = sum(v["speakers"] for v in stats["packs"].values())
    fleurs = {}
    for f in a.fleurs:
        fleurs.update(json.loads(f.read_text())["models"]["melati"])
    langs = merged([count(src) for src in packs.values()])
    for k, v in langs.items():
        v["videos"] = len(videos[k])
        v["fleurs"] = {x: fleurs[k][x] for x in ("unit", "error_rate")} if k in fleurs else None
    stats["languages"] = langs
    stats["videos"] = len(set().union(*videos.values()))
    (a.hf / "yodas" / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print({c: stats[c] for c in PARTS.values()}, stats["packs"], stats["videos"], "videos,", len(langs), "languages")
    print("YODAS_RELEASE_DONE")


if __name__ == "__main__":
    main()
