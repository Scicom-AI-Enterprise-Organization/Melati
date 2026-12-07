#!/usr/bin/env python3
"""Is the sound in the generated audio? A judge that is not the round trip's Whisper. RUNS ON A GPU, in .venv-sed.

    python -m roundtrip.sound_check --rt $MELATI_DATA/roundtrip6 --pair ft_tagged:ft_plain --pair nv_tagged:nv_plain \
        --out $MELATI_DATA/roundtrip6/eval/sounds.json

The round trip's Whisper was trained on the same tags as the TTS, so a tag it does not write back may be a sound the
TTS did not make or a sound the Whisper does not write for synthetic audio. This asks AudioSet's frame-level taggers
(PretrainedSED's BEATs, ATST-F and M2D averaged, the pipeline's own AudioSet pass: nonverbal/audioset_pass.py), which
never saw a Melati tag. A clip's score for a kind is its most probable frame. For each kind and each pair of a
tagged generation and the same rows spoken with no tag:

    asked      the rows whose text holds the kind: the score in the recorded audio, in the tagged generation and in the
               plain one; the share at the threshold or more; the share of rows where tagged is above plain
    not_asked  the other rows, the same shares: what the tagger says where nothing was asked
    auc        how well the score tells the asked rows from the others, in recorded and in generated audio (0.5: not
               at all). A kind the tagger cannot tell apart in recorded audio is not measured by this check.

The thresholds are the export's where it has one (melati.stage_export `audioset_thresholds`), else --threshold. Per
clip scores stay in <rt>/eval/sounds/<source>.jsonl; --out holds no row id.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from roundtrip.tags import tags

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nonverbal"))

MODEL = "BEATs+ATST-F+M2D"
KINDS = ["laughs", "breathes", "sniffs", "coughs", "clears throat", "sighs", "gasps", "sneezes", "cries", "hums",
         "screams", "groans", "whisper", "shout"]
EXPORT = {"laughs": 0.3, "sniffs": 0.15, "clears throat": 0.2, "coughs": 0.5}


def auc(pos, neg):
    """The chance that a row of pos scores above a row of neg (ties count half)."""
    if not len(pos) or not len(neg):
        return None
    x = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]                   # ties share their mean rank
    return round(float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 4)


def peaks(tagger, idx, clips):
    from audioset_eval import tag_probs
    out = []
    for j in range(0, len(clips), 256):
        for p in tagger(clips[j:j + 256]):
            pr = tag_probs(p, idx)
            out.append({k: round(float(pr[k].max()), 4) for k in idx})
    return out


def load(rt, source):
    """-> [(id, tagged_text, clip at 16 kHz)]"""
    from audioset_eval import read16
    if source == "real":
        import pyarrow.parquet as pq
        want = {json.loads(x)["id"] for x in open(rt / "roundtrip.jsonl")}
        meta = {r["id"]: r["tagged_text"] for r in pq.read_table(rt / "meta.parquet", columns=["id", "tagged_text"]).to_pylist()
                if r["id"] in want}
        items = []
        for j in sorted((rt / "pcm").glob("*.json")):
            ix = json.load(open(j))
            mm = None
            for rid, off, n in zip(ix["ids"], ix["offsets"], ix["lengths"]):
                if rid in meta:
                    mm = np.memmap(rt / "pcm" / f"{j.stem}.bin", dtype=np.int16, mode="r") if mm is None else mm
                    items.append((rid, meta[rid], mm[off:off + min(n, 480000)].astype(np.float32) / 32768))
        return items
    items = []
    for line in open(rt / "gen" / source / "tokens.jsonl"):
        r = json.loads(line)
        wav = rt / "gen" / source / "wav" / f"{r['id']}.wav"
        if wav.exists():
            items.append((r["id"], r["tagged_text"], read16(str(wav))[:480000]))
    return items


def scores(rt, source, tagger, idx):
    """{id: (kinds asked, {kind: peak})}, cached beside the eval files."""
    f = rt / "eval" / "sounds" / f"{source}.jsonl"
    if not f.exists():
        items = load(rt, source)
        pk = peaks(tagger(), idx, [x for _, _, x in items])
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "w") as fh:
            for (rid, text, _), p in zip(items, pk):
                fh.write(json.dumps({"id": rid, "asked": sorted(set(tags(text))), "peak": p}) + "\n")
        print(f"[sounds] {source}: {len(items)} clips", flush=True)
    return {r["id"]: (set(r["asked"]), r["peak"]) for r in map(json.loads, open(f))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--pair", action="append", required=True, help="<tagged generation>:<plain generation>")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from audioset_eval import TAGS, Tagger, class_index
    names = class_index()
    idx = {k: [names[x] for x in TAGS[k] if x in names] for k in KINDS}
    idx = {k: v for k, v in idx.items() if v}
    made = []

    def tagger():
        if not made:
            made.append(Tagger(MODEL, batch=a.batch))
        return made[0]

    real = scores(a.rt, "real", tagger, idx)
    res = {"model": MODEL, "threshold": {k: EXPORT.get(k, a.threshold) for k in idx}, "pairs": {}}
    sh = lambda v, t: round(float((np.asarray(v) >= t).mean()), 4) if len(v) else None   # noqa: E731
    med = lambda v: round(float(np.median(v)), 4) if len(v) else None   # noqa: E731
    for pair in a.pair:
        tn, pn = pair.split(":")
        tg, pl = scores(a.rt, tn, tagger, idx), scores(a.rt, pn, tagger, idx)
        ids = sorted(set(tg) & set(pl))
        out = {"rows": len(ids), "kinds": {}}
        for k in idx:
            t = res["threshold"][k]
            yes = [i for i in ids if k in tg[i][0]]
            no = [i for i in ids if k not in tg[i][0]]
            col = lambda src, rows: np.array([src[i][1][k] for i in rows if i in src])   # noqa: E731,B023
            ty, py, ry = col(tg, yes), col(pl, yes), col(real, yes)
            tn_, rn = col(tg, no), col(real, no)
            out["kinds"][k] = {
                "asked": {"rows": len(yes), "real_median": med(ry), "tagged_median": med(ty), "plain_median": med(py),
                          "real_at_threshold": sh(ry, t), "tagged_at_threshold": sh(ty, t), "plain_at_threshold": sh(py, t),
                          "tagged_above_plain": round(float((ty > py).mean()), 4) if len(yes) else None},
                "not_asked": {"rows": len(no), "real_at_threshold": sh(rn, t), "tagged_at_threshold": sh(tn_, t)},
                "auc": {"real": auc(ry, rn), "tagged": auc(ty, tn_)}}
        res["pairs"][pair] = out
        print(f"== {pair}: {len(ids)} rows")
        for k, v in out["kinds"].items():
            y = v["asked"]
            if y["rows"]:
                print(f"  {k:14s} n={y['rows']:4d}  at threshold: real {y['real_at_threshold']}  tagged {y['tagged_at_threshold']}"
                      f"  plain {y['plain_at_threshold']}  unasked {v['not_asked']['tagged_at_threshold']}"
                      f"  auc real {v['auc']['real']} tagged {v['auc']['tagged']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("SOUND_CHECK_DONE")


if __name__ == "__main__":
    main()
