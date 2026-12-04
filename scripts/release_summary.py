#!/usr/bin/env python3
"""The release check's numbers as aggregate JSON for results/release/, with every row id and every transcript left out.

deploy/box_release_check.sh and deploy/box_release_sample.sh write their results under $MELATI_DATA/release_check:
out/release_text_check.json holds the ids and the text of the rows it found, the server probes quote the answers
that were exchanged, and stats.json carries example rows. results/ holds aggregates only (never a transcript of a real
recording), so this copies the counts and drops the rest.

    python scripts/release_summary.py --src $MELATI_DATA/release_check --out results/release
"""
import argparse
import json
from pathlib import Path

# keys that hold rows, ids or text
DROP = {"rows_whose_text_is_not_their_clip", "candidates", "single", "recordings_list", "picked_in_order", "things",
        "digit_examples", "everything", "titles"}


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items()
                if k not in DROP and not k.startswith("examples") and not k.startswith("most_")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def check(x, path=""):
    """No sentence may be left: a string value with three spaces or more is text, not a label."""
    if isinstance(x, dict):
        for k, v in x.items():
            check(v, f"{path}/{k}")
    elif isinstance(x, list):
        for v in x:
            check(v, path)
    elif isinstance(x, str) and x.count(" ") >= 3 and "as kept in" not in x:
        raise SystemExit(f"text left in {path}: {x[:60]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "release")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    J = lambda rel: json.loads((a.src / rel).read_text())
    sel = J("sample/selection.json")
    sel["recordings"] = len(sel["recordings"])
    sel.pop("repeated", None)                    # recording ids
    probe = {name: J(f"out/{f}")["server"] for name, f in (("seqs256", "server_probe_release.json"),
                                                         ("seqs64", "server_probe_seqs64.json"),
                                                         ("seqs32", "server_probe_seqs32.json"))}
    out = {"sample_stats.json": J("sample/hf/stats.json"), "text_check.json": J("out/release_text_check.json"),
           "server_probe.json": probe, "diar_probe.json": J("out/diar_probe.json"),
           "followup.json": J("out/followup.json"), "selection.json": sel}
    for name, d in out.items():
        d = strip(d)
        check(d, name)
        (a.out / name).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
        print(f"-> {a.out / name}")


if __name__ == "__main__":
    main()
