#!/usr/bin/env python3
"""Per tag kind, how far two independent labellers agree on the same rows: Melati's pseudo-label and a Whisper that
never trained on those rows (the cross-fold labels of stt_train.py --hold-out). CPU.

    python -m roundtrip.kappa --rt $MELATI_DATA/roundtrip2 --labels h0/fold_0of2.jsonl --labels h1/fold_1of2.jsonl \
        --out $MELATI_DATA/roundtrip2/kappa.json

With --against, the first labeller is another Whisper's labels of the same rows instead of the pseudo-label (two
models that never saw the recording, on a source neither trained on), and --only keeps the rows whose id starts with
a prefix (one source of several).

Neither side is ground truth, so the agreement is Cohen's kappa over rows (a kind present in the row or not): 0 at
chance, 1 when the two agree on every row. A kind two independent labellers cannot agree on is one a TTS and an STT
cannot learn consistently either, so the round trip trains only kinds at or over a kappa floor. Writes per kind the
four cells, both rates, kappa, and the Landis and Koch band.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from roundtrip.tags import tags

BANDS = [(0.8, "almost perfect"), (0.6, "substantial"), (0.4, "moderate"), (0.2, "fair"), (0.0, "slight")]


def kappa(both, a_only, b_only, neither):
    n = both + a_only + b_only + neither
    if not n:
        return None
    po = (both + neither) / n
    pa, pb = (both + a_only) / n, (both + b_only) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--labels", action="append", required=True, help="eval/<name>/fold_*.jsonl (id, ref, hyp)")
    ap.add_argument("--against", action="append", default=[], help="eval/<name>/*.jsonl of a second STT: its "
                    "labels stand where the pseudo-labels did")
    ap.add_argument("--only", default="", help="rows whose id starts with this")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    other = {}
    for p in a.against:
        for line in open(a.rt / "eval" / p):
            r = json.loads(line)
            other[r["id"]] = r["hyp"]
    cells = defaultdict(Counter)
    rows = 0
    for p in a.labels:
        for line in open(a.rt / "eval" / p):
            r = json.loads(line)
            if not r["id"].startswith(a.only) or (a.against and r["id"] not in other):
                continue
            ref, hyp = set(tags(other[r["id"]] if a.against else r["ref"])), set(tags(r["hyp"]))
            rows += 1
            for k in ref | hyp:
                cells[k]["both" if k in ref and k in hyp else "ref_only" if k in ref else "hyp_only"] += 1
    out = {"rows": rows, "kinds": {}}
    for k, c in sorted(cells.items(), key=lambda x: -(x[1]["both"] + x[1]["ref_only"])):
        neither = rows - c["both"] - c["ref_only"] - c["hyp_only"]
        kp = kappa(c["both"], c["ref_only"], c["hyp_only"], neither)
        out["kinds"][k] = {"both": c["both"], "pseudo_only": c["ref_only"], "stt_only": c["hyp_only"],
                           "pseudo_rows": c["both"] + c["ref_only"], "stt_rows": c["both"] + c["hyp_only"],
                           "kappa": None if kp is None else round(kp, 4),
                           "band": None if kp is None else next(b for t, b in BANDS if kp >= t) if kp >= 0 else "none"}
    a.out.write_text(json.dumps(out, indent=1))
    for k, v in out["kinds"].items():
        print(f"{k:14s} pseudo {v['pseudo_rows']:7d} stt {v['stt_rows']:7d} both {v['both']:7d} kappa {v['kappa']} "
              f"{v['band']}")
    print("KAPPA_DONE")


if __name__ == "__main__":
    main()
