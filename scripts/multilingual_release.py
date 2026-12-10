#!/usr/bin/env python3
"""Melati's rows of Emilia-YODAS clips (scripts/emilia_sources.py) as the dataset's `multilingual` configuration.
CPU; the audio is copied as packed, not decoded.

    python scripts/multilingual_release.py --run $MELATI_DATA/emilia_ml/pilot --run $MELATI_DATA/emilia_ml/rest \
        --report results/multilingual/pilot.json --report results/multilingual/rest.json --hf <release folder>

Each --run is a run folder packed by build_hf_dataset.py (hf/data/train-*.parquet); each --report is
scripts/multilingual_report.py's summary of the run in the same order. The shards are copied into
<hf>/multilingual/train-<run>-NNNNN.parquet with `source` and `youtube_id` set (place()), and <hf>/multilingual/stats.json holds the
per-language totals the card prints. Stops if a row id repeats or a shard's columns differ from the default
configuration's.
"""
import argparse
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = "Amphion/Emilia-Dataset"


def merge(reports: list[dict]) -> dict:
    """Per language over runs: sums, and hour-weighted rates."""
    out = {}
    for lang in sorted({k for r in reports for k in r}):
        c = [r[lang] for r in reports if lang in r]
        ch, rh = sum(x["clip_hours"] for x in c), sum(x["row_hours"] for x in c)
        written = {}
        for x in c:
            for k, v in x["language_written"].items():
                written[k] = written.get(k, 0) + v
        kinds = {}
        for x in c:
            for k, v in x["tags_per_hour"].items():
                kinds[k] = kinds.get(k, 0.0) + v * x["row_hours"]
        cer = [(x["cer_vs_emilia"], x["clip_hours"]) for x in c if x["cer_vs_emilia"] is not None]
        al = [(x["align_median"], x["row_hours"]) for x in c if x["align_median"] is not None]
        out[lang] = {
            "clips": sum(x["clips"] for x in c), "clips_with_rows": sum(x["clips_with_rows"] for x in c),
            "rows": sum(x["rows"] for x in c), "clip_hours": round(ch, 2), "row_hours": round(rh, 2),
            "kept_share": round(rh / ch, 4) if ch else None,
            "own_language_share": round(written.get(lang, 0) / sum(written.values()), 4) if written else None,
            "cer_vs_emilia": round(sum(v * w for v, w in cer) / sum(w for _, w in cer), 4) if cer else None,
            "align_median": round(sum(v * w for v, w in al) / sum(w for _, w in al), 4) if al else None,
            "tags_per_hour": {k: round(v / rh, 1) for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])} if rh else {}}
    return out


EMILIA_ID = re.compile(r"^y[a-z]{2}[A-Z]{2}_(.{11})_W\d+$")      # Emilia-YODAS: y<lang><LANG>_<video>_W<index>


def place(src: Path, dst: Path):
    """The shard as the pack wrote it, with its source named: the pack wrote the podcasts' name into every row, and
    no youtube_id (the video is in Emilia's clip id)."""
    if dst.exists():
        dst.unlink()
    t = pq.read_table(src)
    vids = [(m.group(1) if (m := EMILIA_ID.match(r)) else None) for r in t.column("recording").to_pylist()]
    for name, col in (("source", pa.array([SOURCE] * t.num_rows, pa.string())), ("youtube_id", pa.array(vids, pa.string()))):
        t = t.set_column(t.schema.get_field_index(name), name, col)
    pq.write_table(t, dst, compression="zstd", row_group_size=100)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, action="append", required=True)
    ap.add_argument("--report", type=Path, action="append", required=True)
    ap.add_argument("--hf", type=Path, required=True)
    a = ap.parse_args()
    assert len(a.run) == len(a.report), "one --report a --run"
    default = sorted((a.hf / "data").glob("train-*.parquet"))
    want = pq.read_schema(default[0]).names if default else None
    out = a.hf / "multilingual"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("train-*.parquet"):
        old.unlink()
    seen, rows, secs, nbytes, shards = set(), 0, 0.0, 0, 0
    for run in a.run:
        for i, p in enumerate(sorted((run / "hf" / "data").glob("train-*.parquet"))):
            names = pq.read_schema(p).names
            assert want is None or names == want, f"{p}: columns differ from the default configuration's"
            t = pq.read_table(p, columns=["id", "duration"])
            ids = t.column("id").to_pylist()
            dup = seen.intersection(ids)
            assert not dup and len(set(ids)) == len(ids), f"{p}: row ids repeat ({len(dup)})"
            seen.update(ids)
            rows += len(ids)
            secs += sum(t.column("duration").to_pylist())
            dst = out / f"train-{run.name}-{i:05d}.parquet"
            place(p, dst)
            nbytes += dst.stat().st_size
            shards += 1
    langs = merge([json.loads(r.read_text()) for r in a.report])
    stats = {"rows": rows, "hours": round(secs / 3600, 2), "shards": shards, "gib": round(nbytes / 2 ** 30, 2),
             "clips": sum(v["clips"] for v in langs.values()),
             "clip_hours": round(sum(v["clip_hours"] for v in langs.values()), 1),
             "source": SOURCE, "source_subset": "Emilia-YODAS", "source_licence": "CC BY 4.0", "languages": langs}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print(f"{shards} shards, {rows:,} rows, {stats['hours']} h, {stats['gib']} GiB -> {out}")
    print("MULTILINGUAL_RELEASE_DONE")


if __name__ == "__main__":
    main()
