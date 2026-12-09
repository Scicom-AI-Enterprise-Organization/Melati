#!/usr/bin/env python3
"""Melati's labellers, and their vote, scored against labellers outside Melati on the same clips. CPU.

    python -m roundtrip.outside build --set nvspeech:<nva1>/meta.parquet:<part_a>/nv_text.jsonl:<part_a>/rt/pcm \
        --set ... --sample 5000 --out $MELATI_DATA/retag/ext
    python -m roundtrip.outside score --rt $MELATI_DATA/retag/ext --stt h0=h0/split_ext.jsonl --stt g0=g0/split_ext.jsonl \
        --vote pseudo+h0+g0 --out results/retag/outside.json

`build` makes a round-trip folder of clips another labeller tagged (NVSpeech's recogniser on Emilia-NV, ElevenLabs
Scribe on English Emilia clips): --sample clips of each set at random (or the
set's own `:clips`; seed 0; 0 takes all), every row of a clip, its
pseudo-labels (roundtrip/candidates.py's meta under any config) as `tagged_text`, split `ext`, the outside labeller's
kinds in Melati's names, and links to the 16 kHz audio, so roundtrip/stt_eval.py --source split:ext labels it.

`score` compares at clip level, as scripts/emilia_nv_compare.py does (a clip is one utterance of the outside set;
NVSpeech places a tag between Chinese characters, which no word alignment maps): a labeller writes a kind in a clip
when any of the clip's rows holds it. Per kind and outside labeller: precision, recall and Cohen's kappa of the
pseudo-labels, of each STT, and of each --vote (a kind kept in a clip where at least two of the named labellers
write it). Kinds the outside labeller writes in fewer than --min-pos clips are left out of its averages.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

SHARED = {"Laughter": "laughs", "Breathing": "breathes", "Cough": "coughs", "Sigh": "sighs", "Crying": "cries",
          "ClearsThroat": "clears throat", "Sniff": "sniffs", "Gasp": "gasps"}
NV_TAG = re.compile(r"\[([A-Za-z]+(?:-[a-z]+)?)\]")
COLS = ["id", "recording", "speaker", "duration", "language", "tagged_text", "split"]


def build(a):
    import pyarrow as pa
    import pyarrow.parquet as pq

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pcm").mkdir(exist_ok=True)
    tables = []
    for s in a.set:
        parts = s.split(":")
        name, meta, text, pcm = parts[:4]
        n = int(parts[4]) if len(parts) > 4 else a.sample
        outside = {}
        for line in open(text):
            r = json.loads(line)
            outside[r["id"]] = sorted({SHARED[t] for t in NV_TAG.findall(r.get("nv_text") or "") if t in SHARED})
        t = pq.read_table(meta, columns=COLS)
        recs = sorted(set(t.column("recording").to_pylist()) & set(outside))
        if n and n < len(recs):
            recs = random.Random(0).sample(recs, n)
        keep = set(recs)
        t = t.filter(pa.array([r in keep for r in t.column("recording").to_pylist()]))
        t = t.set_column(t.column_names.index("split"), "split", pa.array(["ext"] * t.num_rows))
        t = t.append_column("labeller", pa.array([name] * t.num_rows))
        t = t.append_column("outside", pa.array([json.dumps(outside[r]) for r in t.column("recording").to_pylist()]))
        tables.append(t)
        for f in Path(pcm).iterdir():
            link = a.out / "pcm" / f.name
            if f.suffix in (".json", ".bin") and not link.exists():
                link.symlink_to(f.resolve())
        print(f"{name}: {len(keep)} clips, {t.num_rows} rows")
    pq.write_table(pa.concat_tables(tables), a.out / "meta.parquet")
    print("OUTSIDE_BUILD_DONE")


def kappa(b, oy, ox, ne):
    n = b + oy + ox + ne
    if not n:
        return None
    po = (b + ne) / n
    py, px = (b + oy) / n, (b + ox) / n
    pe = py * px + (1 - py) * (1 - px)
    return (po - pe) / (1 - pe) if pe < 1 else None


def score(a):
    import pyarrow.parquet as pq

    from roundtrip.tags import tags

    meta = pq.read_table(a.rt / "meta.parquet", columns=["id", "recording", "tagged_text", "labeller", "outside"])
    meta = meta.to_pylist()
    clip_of = {r["id"]: r["recording"] for r in meta}
    who = {r["recording"]: r["labeller"] for r in meta}
    ref = {r["recording"]: set(json.loads(r["outside"])) for r in meta}
    has = {"pseudo": defaultdict(set)}
    for r in meta:
        has["pseudo"][r["recording"]] |= set(tags(r["tagged_text"]))
    labelled = {}
    for spec in a.stt:
        name, path = spec.split("=", 1)
        has[name] = defaultdict(set)
        labelled[name] = set()
        for line in open(a.rt / "eval" / path):
            r = json.loads(line)
            c = clip_of.get(r["id"])
            if c is not None:
                has[name][c] |= set(tags(r["hyp"]))
                labelled[name].add(c)
    clips = set(ref)
    for s in labelled.values():           # score only clips every STT labelled
        clips &= s
    for v in a.vote:
        names = v.split("+")
        has[v] = defaultdict(set)
        for c in clips:
            count = defaultdict(int)
            for n in names:
                for k in has[n][c]:
                    count[k] += 1
            has[v][c] = {k for k, m in count.items() if m >= 2}
    kinds = sorted(set(SHARED.values()))
    out = {"clips": {}, "labellers": {}}
    for lab in sorted(set(who.values())):
        cs = [c for c in clips if who[c] == lab]
        out["clips"][lab] = len(cs)
        for name in has:
            for k in kinds:
                b = oy = ox = ne = 0
                for c in cs:
                    y, x = k in ref[c], k in has[name][c]
                    b += y and x; oy += y and not x; ox += x and not y; ne += not x and not y
                if b + oy < a.min_pos:
                    continue
                kp = kappa(b, oy, ox, ne)
                out["labellers"].setdefault(name, {}).setdefault(k, {})[lab] = {
                    "outside": b + oy, "melati": b + ox, "both": b,
                    "precision": round(b / (b + ox), 4) if b + ox else None, "recall": round(b / (b + oy), 4),
                    "kappa": None if kp is None else round(kp, 4)}
    for name, d in out["labellers"].items():
        for k, per in d.items():
            ks = [v["kappa"] for v in per.values() if v["kappa"] is not None]
            per["mean_kappa"] = round(sum(ks) / len(ks), 4) if ks else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    names = list(has)
    print(f"{'kind':14s} " + " ".join(f"{n[:16]:>16s}" for n in names))
    for k in kinds:
        row = [out["labellers"].get(n, {}).get(k, {}).get("mean_kappa") for n in names]
        print(f"{k:14s} " + " ".join(f"{'-' if v is None else f'{v:.3f}':>16s}" for v in row))
    print("OUTSIDE_SCORE_DONE")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--set", action="append", required=True, help="labeller:meta.parquet:nv_text.jsonl:pcm folder[:clips]")
    b.add_argument("--sample", type=int, default=0)
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--rt", type=Path, required=True)
    s.add_argument("--stt", action="append", default=[], help="name=<eval subpath>.jsonl")
    s.add_argument("--vote", action="append", default=[], help="names joined by +: kept where two of them agree")
    s.add_argument("--min-pos", type=int, default=20)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else score(a)


if __name__ == "__main__":
    main()
