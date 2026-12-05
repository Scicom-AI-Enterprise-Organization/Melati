#!/usr/bin/env python3
"""Every row's tags drawn again from what the pipeline stored, under a looser, wider config. CPU, no model.

    python -m roundtrip.candidates --work $MELATI_DATA/pack/work --rt $MELATI_DATA/roundtrip \
        --config roundtrip/candidates.json --out $MELATI_DATA/roundtrip2

The pipeline measured each tag's threshold on labelled corpora, and left out every kind it could not measure there.
The round trip measures instead whether a kind is consistent enough with its audio for a TTS to perform it and an STT
to hear it. So the candidates are wide: more kinds (sighs, gasps, crying, sneezes, shouting, pauses, fast and slow
speech, disgust) and lower thresholds; what survives the round trip decides the release's.

A row keeps its published cut (melati.stage_export `fixed_cuts`), so its audio, its 16 kHz copy and its speech
tokens stay valid: a new sound outside it is left out. Writes <out>/meta.parquet: the round trip's meta.parquet
(same rows, same split) with the candidate `tagged_text` (the published one as `tagged_text_v1`) and `tag_conf`
(each tag's confidence, in order), plus <out>/candidates.json (counts by kind and split).
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ARGS = None


def one(rec_id):
    from melati.pipeline import export_rows

    cfg = dict(ARGS["cfg"], fixed_cuts=ARGS["cuts"].get(rec_id, {}))
    out = []
    for row, _ in export_rows(Path(ARGS["work"]), {"id": rec_id}, cfg, audio=False):
        ann = json.loads(row["annotation"])
        conf = [[e["kind"], e["conf"]] for e in ann.get("events", [])]
        conf += [[s["label"], s["conf"]] for s in ann.get("emotion", []) + ann.get("delivery", [])]
        out.append((row["id"], row["tagged_text"], json.dumps(conf)))
    return out


def init(args):
    global ARGS
    ARGS = args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--rt", type=Path, required=True, help="the first round's folder: meta.parquet, its split")
    ap.add_argument("--hf", type=Path, required=True, help="the packed dataset, for each row's published cut")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from roundtrip.tags import tags

    meta = pq.read_table(a.rt / "meta.parquet")
    cuts = {}
    for p in sorted((a.hf / "data").glob("train-*.parquet")):
        t = pq.read_table(p, columns=["id", "recording", "start", "end"]).to_pydict()
        for i, rec, s, e in zip(t["id"], t["recording"], t["start"], t["end"]):
            cuts.setdefault(rec, {})[i] = [s, e]
    recs = sorted(cuts)[:a.limit or None]
    cfg = json.loads(a.config.read_text())
    cfg.pop("_doc", None)
    got = {}
    with ProcessPoolExecutor(a.procs, initializer=init,
                             initargs=({"cfg": cfg, "cuts": cuts, "work": str(a.work)},)) as ex:
        for k, rows in enumerate(ex.map(one, recs, chunksize=8), 1):
            for i, text, conf in rows:
                got[i] = (text, conf)
            if k % 2000 == 0:
                print(f"{k}/{len(recs)}", flush=True)

    ids = meta.column("id").to_pylist()
    keep = [i in got for i in ids]
    new_text = [got[i][0] if i in got else None for i in ids]
    new_conf = [got[i][1] if i in got else None for i in ids]
    meta = meta.rename_columns([c if c != "tagged_text" else "tagged_text_v1" for c in meta.column_names])
    meta = meta.append_column("tagged_text", pa.array(new_text)).append_column("tag_conf", pa.array(new_conf))
    meta = meta.filter(pa.array(keep))
    a.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(meta, a.out / "meta.parquet")

    split = meta.column("split").to_pylist()
    stats = {"rows": len(split), "missing": len(ids) - sum(keep), "changed": 0, "by_split": {}}
    by = {"train": [Counter(), Counter()], "test": [Counter(), Counter()]}
    for s, t_new, t_old in zip(split, meta.column("tagged_text").to_pylist(), meta.column("tagged_text_v1").to_pylist()):
        by[s][0].update(tags(t_new)); by[s][1].update(tags(t_old))
        stats["changed"] += t_new != t_old
    for s, (n, o) in by.items():
        stats["by_split"][s] = {k: {"v1": o[k], "candidates": n[k]} for k in sorted(set(n) | set(o))}
    stats["config"] = cfg
    (a.out / "candidates.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "config"}, indent=1))
    print("CANDIDATES_DONE")


if __name__ == "__main__":
    main()
