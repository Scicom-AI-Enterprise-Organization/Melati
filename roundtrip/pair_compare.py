#!/usr/bin/env python3
"""Two TTS models set side by side on the same rows under one judge. CPU.

    python -m roundtrip.pair_compare --score $MELATI_DATA/r8b/ev/eval/v4j/score.json \\
        --pair n8_tagged:n6s_tagged --pair n8o_tagged:n6_tagged --pair n8_g2:n6_g2 \\
        --out results/roundtrip/round8_vs_round6.json

Reads one score.json of roundtrip/stt_eval.py. Each pair names two generations of the same rows with the same tags
asked, made by two models: recall and precision over every emotion and sound tag (roundtrip/judge_compare.py's
summary), each kind's, and the difference. Counts and rates only.
"""
import argparse
import json
from pathlib import Path

from roundtrip.judge_compare import summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", type=Path, required=True)
    ap.add_argument("--pair", action="append", required=True, help="a:b, two generation names")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    s = {k.split(":", 1)[-1]: v for k, v in json.loads(a.score.read_text()).items()}
    out = {"pairs": {}}
    for p in a.pair:
        x, y = p.split(":")
        A, B = summary(s[x]), summary(s[y])
        kinds = {k: {"asked": v["asked"], "recall": [v["recall"], B["per_kind"].get(k, {}).get("recall")],
                     "precision": [v["precision"], B["per_kind"].get(k, {}).get("precision")]}
                 for k, v in A["per_kind"].items()}
        out["pairs"][p] = {x: {k: v for k, v in A.items() if k != "per_kind"},
                           y: {k: v for k, v in B.items() if k != "per_kind"},
                           "recall_diff": round(A["recall"] - B["recall"], 4),
                           "precision_diff": round(A["precision"] - B["precision"], 4),
                           "per_kind": kinds}
        print(f"{x:12s} {A['recall']} / {A['precision']} short {A['short_recall']}   "
              f"{y:12s} {B['recall']} / {B['precision']} short {B['short_recall']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
