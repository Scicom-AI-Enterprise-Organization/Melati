#!/usr/bin/env python3
"""The same generations under two judges: what a newer tag-writing Whisper finds in speech an older one scored. CPU.

    python -m roundtrip.judge_compare --rt $MELATI_DATA/roundtrip6 --new v3j --old ft --old guided --old c16 \\
        --old x16 --old x26 --old x36 --old x46 --old x56 --out results/roundtrip/rejudge_v3.json
    python -m roundtrip.judge_compare --rt $MELATI_DATA/roundtrip6 --new v4j --old v3j \\
        --out results/roundtrip/rejudge_v4_v3.json

Reads <rt>/eval/<judge>/score.json (roundtrip/stt_eval.py). For every generation the new judge scored and one of the
old folders scored too: recall and precision over every emotion and sound tag the prompt asked for, and the recall
of the short sounds, under each judge. A judge that writes more tags finds more of what was asked and also more of
what was not, so precision is given beside recall. Counts and rates only.
"""
import argparse
import json
from pathlib import Path

SPEED = ("fast", "slow", "loud", "soft")
SHORT = ("gasps", "coughs", "cries", "pause", "sighs", "clears throat", "sniffs")


def summary(s):
    pk = {k: v for k, v in s["per_kind"].items() if k not in SPEED}
    ref, hyp, both = (sum(v[c] for v in pk.values()) for c in ("ref", "hyp", "both"))
    sr, sb = (sum(pk[k][c] for k in SHORT if k in pk) for c in ("ref", "both"))
    return {"rows": s["rows"], "tags_asked": ref, "recall": round(both / ref, 4) if ref else None,
            "precision": round(both / hyp, 4) if hyp else None, "tags_written": hyp,
            "short_sounds_asked": sr, "short_recall": round(sb / sr, 4) if sr else None,
            "wer_words": s.get("wer_words"),
            "per_kind": {k: {"asked": v["ref"], "recall": v["recall"], "precision": v["precision"]}
                         for k, v in pk.items() if v["ref"] >= 20}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    new = json.loads((a.rt / "eval" / a.new / "score.json").read_text())
    old = {}
    for d in a.old:
        f = a.rt / "eval" / d / "score.json"
        if f.exists():
            for k, v in json.loads(f.read_text()).items():
                old.setdefault(k, v)
    out = {"new_judge": a.new, "old_judges": a.old, "generations": {}}
    for src, s in new.items():
        if src in old:
            out["generations"][src.split(":", 1)[-1]] = {"old": summary(old[src]), "new": summary(s)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for g, v in out["generations"].items():
        print(f"{g:14s} old {v['old']['recall']} / {v['old']['precision']} short {v['old']['short_recall']}"
              f"   new {v['new']['recall']} / {v['new']['precision']} short {v['new']['short_recall']}")


if __name__ == "__main__":
    main()
