#!/usr/bin/env python3
"""How well a recogniser's timestamps place the tags, against the rows' timed text. CPU.

    python -m roundtrip.stt_eval --rt <rt> --stt <model> --stt-name m --source random --timestamps --gpus 0,1
    python -m roundtrip.timed_eval --rt <rt> --answers eval/m/random_timed.jsonl --out results/roundtrip/timed_m.json

The reference is roundtrip/timed.py's text for the row: every point tag a segment between two timestamps, the words
between tags in segments of their own. For each answer: whether its timestamps are well formed (in pairs, never
going back), and for each point tag of the reference that the answer also holds as a segment of its own (matched in
order within a kind), how far the answer's start and end are from the reference's. Word segments are compared where
both sides hold a segment with the same words. Aggregate numbers only.
"""
import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from roundtrip.retext import norm, tokens
from roundtrip.timed import chunks

STAMP = re.compile(r"<\|\d+\.\d\d\|>")


def well_formed(timed: str) -> bool:
    c = chunks(timed)
    if not c or len(STAMP.findall(timed)) != 2 * len(c):
        return False
    return all(a <= b for a, b, _ in c) and all(c[i][1] <= c[i + 1][0] + 1e-6 for i in range(len(c) - 1))


def point_of(text: str):
    """The kind when a segment holds one point tag and no word."""
    t = tokens(text)
    p = [v for k, v in t if k == "p"]
    return p[0] if len(p) == 1 and not any(k == "w" for k, _ in t) else None


def summary(errs):
    if not errs:
        return {"n": 0}
    return {"n": len(errs), "median_s": round(statistics.median(errs), 3),
            "within_0.2s": round(sum(e <= 0.2 for e in errs) / len(errs), 4),
            "within_0.5s": round(sum(e <= 0.5 for e in errs) / len(errs), 4)}


def main():
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--answers", required=True, help="<rt>/eval/<this>, stt_eval.py --timestamps")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ref = {r["id"]: r["timed_text"] for r in pq.read_table(a.rt / "meta.parquet", columns=["id", "timed_text"]).to_pylist()
           if r["timed_text"]}
    n = Counter()
    start, end = defaultdict(list), defaultdict(list)
    wstart, wend = [], []
    for line in open(a.rt / "eval" / a.answers):
        r = json.loads(line)
        if r["id"] not in ref:
            continue
        n["rows"] += 1
        ok = well_formed(r.get("timed", ""))
        n["well_formed"] += ok
        if not ok:
            continue
        rc, hc = chunks(ref[r["id"]]), chunks(r["timed"])
        left = defaultdict(list)
        for x in hc:
            k = point_of(x[2])
            if k:
                left[k].append(x)
        for x in rc:
            k = point_of(x[2])
            if not k:
                continue
            n[f"ref|{k}"] += 1
            if left[k]:
                y = left[k].pop(0)
                n[f"timed|{k}"] += 1
                start[k].append(abs(y[0] - x[0])); end[k].append(abs(y[1] - x[1]))
        hw = {" ".join(norm(v) for t, v in tokens(x[2]) if t == "w"): x for x in hc if not point_of(x[2])}
        for x in rc:
            if point_of(x[2]):
                continue
            key = " ".join(norm(v) for t, v in tokens(x[2]) if t == "w")
            n["ref_word_segments"] += 1
            if key and key in hw:
                n["same_word_segments"] += 1
                wstart.append(abs(hw[key][0] - x[0])); wend.append(abs(hw[key][1] - x[1]))
    kinds = sorted({k.split("|")[1] for k in n if k.startswith("ref|")}, key=lambda k: -n[f"ref|{k}"])
    allk_s = [e for k in kinds for e in start[k]]
    allk_e = [e for k in kinds for e in end[k]]
    out = {"rows": n["rows"], "well_formed": n["well_formed"],
           "point_tags": {"reference": sum(n[f"ref|{k}"] for k in kinds), "given_a_segment": len(allk_s),
                          "start_error": summary(allk_s), "end_error": summary(allk_e)},
           "per_kind": {k: {"reference": n[f"ref|{k}"], "given_a_segment": n[f"timed|{k}"],
                            "start_error": summary(start[k]), "end_error": summary(end[k])} for k in kinds},
           "word_segments": {"reference": n["ref_word_segments"], "same_words": n["same_word_segments"],
                             "start_error": summary(wstart), "end_error": summary(wend)}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("rows", "well_formed", "point_tags", "word_segments")}))


if __name__ == "__main__":
    main()
