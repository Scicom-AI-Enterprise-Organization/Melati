#!/usr/bin/env python3
"""Tags an hour, language by language, in a packed dataset's segment rows. CPU, reads no audio.

    python scripts/tags_by_language.py --hf <pack>/hf --hf <other>/hf --name mined --name random \
        --out results/multilingual/mined_tags.json

For each pack and each language of its rows: rows, hours, and for every tag kind of roundtrip.tags.KINDS the tags
written in `tagged_text` per hour of rows (a scope counted once). `expressive_rows` is the share of rows holding a tag
other than breathes, pause and the delivery scopes.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roundtrip.tags import KINDS, tags  # noqa: E402

PLAIN = {"breathes", "pause", "fast", "slow", "loud", "soft"}


def count(hf: Path):
    rows, secs, expressive = Counter(), Counter(), Counter()
    per = defaultdict(Counter)
    for p in sorted((hf / "data").glob("train-*.parquet")):
        t = pq.read_table(p, columns=["language", "duration", "tagged_text"]).to_pylist()
        for r in t:
            lang = r["language"]
            rows[lang] += 1
            secs[lang] += r["duration"]
            c = tags(r["tagged_text"])
            per[lang].update(c)
            if any(n for k, n in c.items() if k not in PLAIN):
                expressive[lang] += 1
    out = {}
    for lang in sorted(rows, key=lambda x: -secs[x]):
        h = secs[lang] / 3600
        out[lang] = {"rows": rows[lang], "hours": round(h, 2),
                     "expressive_rows": round(expressive[lang] / rows[lang], 4),
                     "per_hour": {k: round(per[lang][k] / h, 2) for k in KINDS if per[lang][k]}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, action="append", required=True)
    ap.add_argument("--name", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert len(a.hf) == len(a.name)
    res = {n: count(h) for h, n in zip(a.hf, a.name)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for n, langs in res.items():
        for lang, v in langs.items():
            print(n, lang, v["hours"], "h", f"expressive {v['expressive_rows']:.1%}", v["per_hour"])
    print("TAGS_BY_LANGUAGE_DONE")


if __name__ == "__main__":
    main()
