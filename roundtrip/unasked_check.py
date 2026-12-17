#!/usr/bin/env python3
"""Is a tag the judge writes unasked a sound in the audio, or the judge's own? CPU.

    python -m roundtrip.unasked_check --rt $MELATI_DATA/roundtrip6 --judge v4j --real-judge v4c \\
        --source nv_tagged --source nv_plain --source x4nv_tagged --out results/roundtrip/unasked_v4.json

A generated row's precision counts as wrong every tag the judge writes that the prompt did not ask for. That is a
fault of the TTS if it made a sound nobody asked for, of the judge if it heard one that is not there, and of neither
if the training labels leave out sounds real speech holds, so the TTS learned to make them unasked. AudioSet's frame
taggers (roundtrip/sound_check.py, cached in <rt>/eval/sounds/<source>.jsonl) never saw a Melati tag, so for each kind
the rows of a source are split four ways by the prompt and the judge:

    hit        asked, and the judge wrote it
    miss       asked, and the judge did not
    unasked    not asked, and the judge wrote it
    quiet      not asked, and the judge did not

and each group gets the tagger's median peak and the share of rows at the kind's threshold. If the unasked group
scores like the hits, the sound is there; if like the quiet rows, the judge invented it. The recorded rows (source
`real`, judged by --real-judge) say how often real speech holds the kind where its label does not. Counts only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from roundtrip.tags import tags

KINDS = ["laughs", "breathes", "sniffs", "coughs", "clears throat", "sighs", "gasps", "cries"]
THRESHOLD = {"laughs": 0.3, "breathes": 0.3, "sniffs": 0.15, "coughs": 0.5, "clears throat": 0.2}


def hyps(path):
    return {r["id"]: set(tags(r["hyp"])) for r in map(json.loads, open(path))}


def group(vals, th):
    if not vals:
        return {"rows": 0}
    v = np.asarray(vals)
    return {"rows": len(v), "median": round(float(np.median(v)), 4), "at_threshold": round(float((v >= th).mean()), 4)}


def check(sounds, hyp):
    out = {}
    for k in KINDS:
        th = THRESHOLD.get(k, 0.3)
        g = {"hit": [], "miss": [], "unasked": [], "quiet": []}
        for rid, r in sounds.items():
            if rid not in hyp or k not in r["peak"]:
                continue
            asked, wrote = k in r["asked"], k in hyp[rid]
            g[("hit" if wrote else "miss") if asked else ("unasked" if wrote else "quiet")].append(r["peak"][k])
        out[k] = {"threshold": th, **{n: group(v, th) for n, v in g.items()}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--judge", required=True, help="eval/<judge>/gen_<source>.jsonl")
    ap.add_argument("--real-judge", help="eval/<judge>/real.jsonl")
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ev = a.rt / "eval"
    load = lambda s: {r["id"]: r for r in map(json.loads, open(ev / "sounds" / f"{s}.jsonl"))}
    out = {"judge": a.judge, "real_judge": a.real_judge, "sources": {}}
    if a.real_judge:
        out["sources"]["real"] = check(load("real"), hyps(ev / a.real_judge / "real.jsonl"))
    for s in a.source:
        out["sources"][s] = check(load(s), hyps(ev / a.judge / f"gen_{s}.jsonl"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for s, v in out["sources"].items():
        for k in ("laughs", "breathes", "coughs", "sniffs"):
            row = "  ".join(f"{n} {v[k][n]['rows']}:{v[k][n].get('median')}/{v[k][n].get('at_threshold')}"
                            for n in ("hit", "miss", "unasked", "quiet"))
            print(f"{s:12s} {k:9s} {row}")


if __name__ == "__main__":
    main()
