#!/usr/bin/env python3
"""Melati's tags beside NVSpeech's on the same Emilia-NV clips: two labellers that never trained on each other. CPU.

    python scripts/emilia_nv_compare.py count --run $MELATI_DATA/emilia_nv/part_a [--config roundtrip/candidates.json] \
        --out counts_a.json
    python scripts/emilia_nv_compare.py merge counts_a.json counts_b.json --out results/emilia_nv/compare.json

`count` reads every finished clip of a run folder (scripts/emilia_nv_sources.py's: `work/`, `nv_text.jsonl`), draws
Melati's rows from the work dir (melati.pipeline.export_rows, every language kept) and sets the tags of all its rows
beside NVSpeech's tagged text, clip by clip. It writes raw counts only, so the runs on two machines add up; with
--per-clip, a jsonl of ids and tag names (no text) for later rounds. `merge` adds counts and scores them.

Scored at clip level (a clip is one utterance; NVSpeech places a tag between Chinese characters, Melati between
aligned words, so positions are not compared):
- the five kinds both write ([Laughter] laughs, [Breathing] breathes, [Cough] coughs, [Sigh] sighs, [Crying] cries):
  both, only NVSpeech, only Melati, neither; Melati's precision and recall taking NVSpeech as the reference, and
  Cohen's kappa, which neither direction privileges;
- every NVSpeech tag (its interjections too: [Surprise-oh], [Question-ei]) against every Melati kind: the share of the
  clips holding that NVSpeech tag in which Melati wrote the kind, beside the kind's share over all clips. A kind that
  rises well above its base rate under an NVSpeech tag hears the same thing (surprised under [Surprise-wa]).
"""
import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SHARED = {"Laughter": "laughs", "Breathing": "breathes", "Cough": "coughs", "Sigh": "sighs", "Crying": "cries",
          "ClearsThroat": "clears throat", "Sniff": "sniffs", "Gasp": "gasps"}   # the last three: Scribe's, not NVSpeech's
NV_TAG = re.compile(r"\[([A-Za-z]+(?:-[a-z]+)?)\]")
ARGS = {}


def init(args):
    ARGS.update(args)


def melati_tags(clip_id):
    from melati.pipeline import export_rows
    from roundtrip.tags import tags

    work = Path(ARGS["work"])
    if not all((work / clip_id / f).exists() for f in ARGS["need"]):
        return clip_id, None
    try:
        rows = export_rows(work, {"id": clip_id}, ARGS["cfg"], audio=False)
    except Exception as e:                       # a clip the pipeline left half-written
        return clip_id, {"error": f"{type(e).__name__}: {e}"[:200]}
    got = Counter()
    for row, _ in rows:
        got.update(tags(row["tagged_text"]))
    return clip_id, {"rows": len(rows), "tags": sorted(got)}


def count(a):
    cfg = json.loads(a.config.read_text()) if a.config else {}
    cfg.pop("_doc", None)
    cfg["minority_languages"] = {}               # every clip counts, whatever language the ASR heard
    nv = {r["id"]: r for r in map(json.loads, (a.run / "nv_text.jsonl").open())}
    ids = sorted(nv)[:a.limit or None]
    c = {"clips": 0, "unfinished": 0, "errors": 0, "no_rows": 0, "melati": Counter(), "nv": Counter(),
         "pair": Counter(), "shared": {k: Counter() for k in SHARED.values()}}
    per = open(a.per_clip, "w") if a.per_clip else None
    args = {"work": str(a.run / "work"), "cfg": cfg, "need": ["fill.jsonl", *a.need]}
    with ProcessPoolExecutor(a.procs, initializer=init, initargs=(args,)) as ex:
        for k, (cid, got) in enumerate(ex.map(melati_tags, ids, chunksize=64), 1):
            if got is None:
                c["unfinished"] += 1
                continue
            if "error" in got:
                c["errors"] += 1
                continue
            c["clips"] += 1
            c["no_rows"] += got["rows"] == 0
            mel = set(got["tags"])
            ref = set(NV_TAG.findall(nv[cid]["nv_text"] or ""))
            c["melati"].update(mel)
            c["nv"].update(ref)
            c["pair"].update(f"{r}|{m}" for r in ref for m in mel)
            for n, m in SHARED.items():
                c["shared"][m][("both" if m in mel else "nv_only") if n in ref else
                               ("melati_only" if m in mel else "neither")] += 1
            if per:
                per.write(json.dumps({"id": cid, "melati": sorted(mel), "nv": sorted(ref)}) + "\n")
            if k % 10000 == 0:
                print(f"{k}/{len(ids)}", flush=True)
    c["config"] = cfg
    a.out.write_text(json.dumps(c, indent=1))
    print(json.dumps({k: c[k] for k in ("clips", "unfinished", "errors", "no_rows")}))
    print("NV_COUNT_DONE")


def kappa(t):
    n = sum(t.values())
    if not n:
        return None
    po = (t["both"] + t["neither"]) / n
    p_nv = (t["both"] + t["nv_only"]) / n
    p_me = (t["both"] + t["melati_only"]) / n
    pe = p_nv * p_me + (1 - p_nv) * (1 - p_me)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def merge(a):
    tot = {"clips": 0, "unfinished": 0, "errors": 0, "no_rows": 0, "melati": Counter(), "nv": Counter(),
           "pair": Counter(), "shared": {k: Counter() for k in SHARED.values()}}
    for p in a.counts:
        c = json.loads(Path(p).read_text())
        for k in ("clips", "unfinished", "errors", "no_rows"):
            tot[k] += c[k]
        for k in ("melati", "nv", "pair"):
            tot[k].update(c[k])
        for m, t in c["shared"].items():
            tot["shared"][m].update(t)
        tot["config"] = c["config"]
    n = tot["clips"]
    shared = {}
    for m, t in tot["shared"].items():
        if not t["both"] + t["nv_only"]:
            continue                                 # a kind this reference labeller never writes
        both, nv_only, me_only = t["both"], t["nv_only"], t["melati_only"]
        shared[m] = {**{k: t[k] for k in ("both", "nv_only", "melati_only", "neither")},
                     "nv_rate": round((both + nv_only) / n, 4), "melati_rate": round((both + me_only) / n, 4),
                     "melati_precision": round(both / (both + me_only), 4) if both + me_only else None,
                     "melati_recall": round(both / (both + nv_only), 4) if both + nv_only else None,
                     "kappa": kappa(t)}
    base = {m: round(v / n, 4) for m, v in sorted(tot["melati"].items(), key=lambda x: -x[1])}
    under = {}
    for r, nr in sorted(tot["nv"].items(), key=lambda x: -x[1]):
        row = {}
        for m in base:
            v = tot["pair"].get(f"{r}|{m}", 0) / nr
            if v >= 0.01:
                row[m] = {"rate": round(v, 4), "lift": round(v / base[m], 2) if base[m] else None}
        under[r] = {"clips": nr, "melati": row}
    out = {"clips": n, "unfinished": tot["unfinished"], "errors": tot["errors"], "no_rows": tot["no_rows"],
           "shared": shared, "melati_rate": base, "nv_rate": {r: round(v / n, 4) for r, v in tot["nv"].most_common()},
           "melati_under_nv_tag": under, "config": tot["config"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"clips": n, "shared": shared}, indent=1))
    print("NV_MERGE_DONE")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--config", type=Path, default=None, help="export settings over melati.stage_export.DEFAULTS")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--per-clip", type=Path, default=None)
    c.add_argument("--need", action="append", default=[],
                   help="count only clips whose work dir holds this file too (audioset.jsonl: the AudioSet pass ran)")
    c.add_argument("--procs", type=int, default=64)
    c.add_argument("--limit", type=int, default=0)
    m = sub.add_parser("merge")
    m.add_argument("counts", nargs="+")
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    count(a) if a.cmd == "count" else merge(a)


if __name__ == "__main__":
    main()
