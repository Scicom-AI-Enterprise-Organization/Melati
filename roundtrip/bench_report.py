#!/usr/bin/env python3
"""Every test a tag Whisper went through (the box's scratch bench.sh), side by side, as one aggregate file. CPU.

    python -m roundtrip.bench_report --data $MELATI_DATA --name rel --name v3 --out results/roundtrip/stt_v3.json

Reads, for each model name:
  NonverbalTTS test and the outside set     e2e/compare_e2e.json (roundtrip/compare_e2e.py score)
  round 6's recorded round-trip rows        roundtrip6/eval/<name>/score.json, source `real`
  YODAS2 test rows, language by language    bench/yodas_<name>.json (roundtrip/by_language.py)
  each expressive set's held-out clips      exprsets/rt/<set>/eval/<name>/score.json, source `split:test`
  FLEURS                                    bench/fleurs_<name>.json (roundtrip/stt_bench.py)
Counts and rates only.
"""
import argparse
import json
from pathlib import Path

KEEP = ("laughs", "breathes", "coughs", "clears throat", "sniffs", "sighs", "gasps", "cries", "pause", "happy", "sad",
        "angry", "surprised", "fearful", "disgusted", "whisper", "shout")


def rp(both, ref, hyp):
    return {"ref": ref, "hyp": hyp, "recall": round(both / ref, 4) if ref else None,
            "precision": round(both / hyp, 4) if hyp else None}


def from_score(s):
    a = s["all_tags"]
    return {"rows": s["rows"], "wer_words": s.get("wer_words"), "cer_words": s.get("cer_words"),
            "all_tags": rp(a["both"], a["ref"], a["hyp"]),
            "untagged_rows_given_a_tag": [s.get("untagged_rows_given_a_tag"), s.get("untagged_rows")],
            "per_kind": {k: {kk: v[kk] for kk in ("ref", "hyp", "recall", "precision")}
                         for k, v in s["per_kind"].items() if k in KEEP and (v["ref"] or v["hyp"])}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--name", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = a.data
    cmp_ = json.loads((d / "e2e" / "compare_e2e.json").read_text()) if (d / "e2e" / "compare_e2e.json").exists() else {}
    out = {"models": {}}
    for n in a.name:
        m = {}
        c = "melati" if n == "rel" else n       # the comparison names the released model `melati`
        if c in cmp_.get("nvtts", {}):
            m["nonverbaltts"] = cmp_["nvtts"][c]
        if c in cmp_.get("ext", {}):
            m["outside"] = cmp_["ext"][c]
        f = d / "roundtrip6" / "eval" / n / "score.json"
        if f.exists():
            m["round6_rows"] = from_score(json.loads(f.read_text())["real"])
        f = d / "bench" / f"yodas_{n}.json"
        if f.exists():
            by = json.loads(f.read_text()).get("split_test", {})
            b = sum(v["all_tags"]["both"] for v in by.values())
            r = sum(v["all_tags"]["ref"] for v in by.values())
            h = sum(v["all_tags"]["hyp"] for v in by.values())
            m["yodas_test"] = {"all_tags": rp(b, r, h), "rows": sum(v["rows"] for v in by.values()),
                               "by_language": {k: {"rows": v["rows"], "error_rate": v["error_rate"], "unit": v["unit"],
                                                   "recall": v["all_tags"]["recall"],
                                                   "precision": v["all_tags"]["precision"]} for k, v in by.items()}}
        sets = {}
        for p in sorted((d / "exprsets" / "rt").glob(f"*/eval/{n}/score.json")):
            s = json.loads(p.read_text())
            if "split:test" in s:
                sets[p.parts[-4]] = from_score(s["split:test"])
        if sets:
            m["expressive_test"] = sets
        f = d / "bench" / f"fleurs_{n}.json"
        if f.exists():
            m["fleurs"] = json.loads(f.read_text())["models"][n]
        out["models"][n] = m
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({n: {k: (v.get("all_tags") if isinstance(v, dict) and "all_tags" in v else "…")
                          for k, v in m.items()} for n, m in out["models"].items()})[:3000])


if __name__ == "__main__":
    main()
