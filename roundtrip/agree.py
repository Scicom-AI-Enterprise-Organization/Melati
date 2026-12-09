#!/usr/bin/env python3
"""Each sound's thresholds set by agreement with labellers outside Melati, not by precision on a labelled set. CPU.

    python -m roundtrip.agree --set nvspeech:<nva>/meta.parquet:<part_a>/nv_text.jsonl \
        --set nvspeech:<nvb>/meta.parquet:<part_b>/nv_text.jsonl --set scribe:<scr>/meta.parquet:<scribe>/nv_text.jsonl \
        --base roundtrip/candidates.json --out-config roundtrip/candidates_agree.json --out results/retag/agree.json

The inputs are roundtrip/candidates.py --peaks over clips another labeller tagged: NVSpeech's recogniser on Emilia-NV
(Mandarin) and ElevenLabs Scribe on English Emilia clips (scripts/emilia_nv_compare.py's names). A clip has a kind
from Melati when any of its labellers (the gap heads, Qwen3-Omni on the gaps, AudioSet's frame taggers) reaches its
threshold for the kind somewhere in the clip. For each kind the thresholds are chosen together, one labeller at a
time over a grid until nothing changes, for the highest Cohen's kappa with the outside labellers, averaged over those
holding --min-pos clips of the kind or more. Kappa favours neither side, so a threshold that writes more of a kind
than the outside labeller hears is penalised as much as one that writes fewer.

A kind whose best kappa is under --min-kappa gets no threshold at all (it is not consistent enough with any outside
ear to keep). Kinds no outside labeller writes keep --base's thresholds. Writes the config (--base with the new
thresholds) and the evidence: per kind the thresholds, the kappa, and each outside labeller's precision and recall
of Melati's tag at the new thresholds, at --base's and at the release's.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SHARED = {"Laughter": "laughs", "Breathing": "breathes", "Cough": "coughs", "Sigh": "sighs", "Crying": "cries",
          "ClearsThroat": "clears throat", "Sniff": "sniffs", "Gasp": "gasps"}
NV_TAG = re.compile(r"\[([A-Za-z]+(?:-[a-z]+)?)\]")
GRID = (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95,
        0.98, 0.99, None)


def kappa(y, x):
    """Cohen's kappa of two boolean arrays."""
    n = len(y)
    if not n:
        return None
    b = float(np.sum(y & x)); oy = float(np.sum(y & ~x)); ox = float(np.sum(~y & x)); ne = n - b - oy - ox
    po = (b + ne) / n
    py, px = (b + oy) / n, (b + ox) / n
    pe = py * px + (1 - py) * (1 - px)
    return (po - pe) / (1 - pe) if pe < 1 else None


def load(sets):
    """-> {labeller: (clips, {kind|src: peaks array}, {kind: outside bool array})}."""
    import pyarrow.parquet as pq

    acc = defaultdict(lambda: ([], [], []))
    for s in sets:
        name, meta, text = s.split(":", 2)
        outside = {}
        for line in open(text):
            r = json.loads(line)
            outside[r["id"]] = {SHARED[t] for t in NV_TAG.findall(r.get("nv_text") or "") if t in SHARED}
        best = defaultdict(dict)
        t = pq.read_table(meta, columns=["recording", "peaks"]).to_pydict()
        for rec, pk in zip(t["recording"], t["peaks"]):
            if pk is None or rec not in outside:
                continue
            for k, v in json.loads(pk).items():
                best[rec][k] = max(best[rec].get(k, 0.0), v)
        for rec, pk in best.items():
            acc[name][0].append(rec); acc[name][1].append(pk); acc[name][2].append(outside[rec])
    out = {}
    for name, (recs, pks, outs) in acc.items():
        keys = sorted({k for p in pks for k in p})
        peaks = {k: np.array([p.get(k, 0.0) for p in pks], np.float32) for k in keys}
        kinds = sorted(set(SHARED.values()))
        ref = {k: np.array([k in o for o in outs]) for k in kinds}
        out[name] = (recs, peaks, ref)
    return out


def tagged(peaks, kind, th):
    """Melati writes the kind where any labeller reaches its threshold."""
    n = len(next(iter(peaks.values())))
    x = np.zeros(n, bool)
    for src, t in th.items():
        v = peaks.get(f"{kind}|{src}")
        if t is not None and v is not None:
            x |= v >= t
    return x


def score(data, kind, th, min_pos):
    per, ks = {}, []
    for name, (_, peaks, ref) in data.items():
        y, x = ref[kind], tagged(peaks, kind, th)
        both = int(np.sum(y & x))
        k = kappa(y, x)
        per[name] = {"clips": len(y), "outside": int(y.sum()), "melati": int(x.sum()), "both": both,
                     "precision": round(both / x.sum(), 4) if x.sum() else None,
                     "recall": round(both / y.sum(), 4) if y.sum() else None,
                     "kappa": None if k is None else round(k, 4)}
        if y.sum() >= min_pos and k is not None:
            ks.append(k)
    return (float(np.mean(ks)) if ks else None), per


def search(data, kind, sources, start, min_pos):
    th = {s: start.get(s) for s in sources}
    best = score(data, kind, th, min_pos)[0]
    best = -1.0 if best is None else best
    for _ in range(4):
        moved = False
        for s in sources:
            for t in GRID:
                trial = dict(th, **{s: t})
                v = score(data, kind, trial, min_pos)[0]
                if v is not None and v > best + 1e-4:
                    best, th, moved = v, trial, True
        if not moved:
            break
    return th, best


def thresholds_of(cfg, kind):
    """A config's thresholds for one kind, by labeller (the names roundtrip/candidates.py's peaks use)."""
    from melati.nonverbal import TO_TAG

    cls = {v: k for k, v in TO_TAG.items()}[kind]
    nv = cfg.get("nv_thresholds") or {}
    return {"audioset": (cfg.get("audioset_thresholds") or {}).get(cls),
            "heads-gap": (nv.get("heads") or {}).get(cls), "omni-gap": (nv.get("omni") or {}).get(cls)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="labeller:peaks meta.parquet:nv_text.jsonl")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--release", type=Path, default=None, help="the release's export config, for comparison")
    ap.add_argument("--out-config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-pos", type=int, default=30)
    ap.add_argument("--min-kappa", type=float, default=0.2)
    a = ap.parse_args()
    from melati.nonverbal import TO_TAG
    from melati.stage_export import DEFAULTS

    data = load(a.set)
    base = json.loads(a.base.read_text())
    release = json.loads(a.release.read_text()) if a.release else DEFAULTS
    cfg = json.loads(a.base.read_text())
    cls_of = {v: k for k, v in TO_TAG.items()}
    report = {"clips": {n: len(d[0]) for n, d in data.items()}, "kinds": {},
              "settings": {"min_pos": a.min_pos, "min_kappa": a.min_kappa, "grid": [t for t in GRID if t is not None]}}
    for kind in sorted(set(SHARED.values())):
        if not any(d[2][kind].sum() >= a.min_pos for d in data.values()):
            continue
        sources = sorted({k.split("|", 1)[1] for d in data.values() for k in d[1] if k.startswith(kind + "|")})
        th, best = search(data, kind, sources, {}, a.min_pos)
        keep = best >= a.min_kappa
        if not keep:
            th = {s: None for s in sources}
        entry = {"thresholds": th, "kappa": round(best, 4), "kept": keep,
                 "agreement": score(data, kind, th, a.min_pos)[1]}
        for label, c in (("base", base), ("release", release)):
            t0 = {s: v for s, v in thresholds_of(c, kind).items() if s in sources}
            k0, per0 = score(data, kind, t0, a.min_pos)
            entry[label] = {"thresholds": t0, "kappa": None if k0 is None else round(k0, 4), "agreement": per0}
        report["kinds"][kind] = entry
        cls = cls_of[kind]
        for src, t in th.items():
            if src == "audioset":
                cfg.setdefault("audioset_thresholds", {})[cls] = t
            else:
                who = src.replace("-gap", "")
                d = cfg.setdefault("nv_thresholds", {}).setdefault(who, {})
                if t is None:
                    d.pop(cls, None)
                else:
                    d[cls] = t
        print(f"{kind:14s} kappa {best:.3f} {'kept' if keep else 'dropped'} {th} "
              f"(base {entry['base']['kappa']}, release {entry['release']['kappa']})")
    cfg["audioset_thresholds"] = {k: v for k, v in cfg.get("audioset_thresholds", {}).items() if v is not None}
    cfg["_doc"] = ("roundtrip/candidates.json with every sound an outside labeller writes thresholded for the highest "
                   "kappa with it (roundtrip/agree.py, results/retag/agree.json)")
    a.out_config.write_text(json.dumps(cfg, indent=1) + "\n")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print("AGREE_DONE")


if __name__ == "__main__":
    main()
