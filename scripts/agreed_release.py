#!/usr/bin/env python3
"""The released rows re-tagged at thresholds set by agreement with outside labellers, as a configuration of the
dataset. CPU, no audio.

    python scripts/agreed_release.py --p1 $MELATI_DATA/retag/p1 --vote vote_v1.json --outside outside_v2.json \
        --hf <release folder>

--p1 is roundtrip/candidates.py's output under roundtrip/candidates_agree.json (thresholds from roundtrip/agree.py:
the highest kappa with NVSpeech and ElevenLabs Scribe). A kind ships when its best agreement with an independent
labeller is --floor or more and no outside labeller that measures it agrees under --outside-floor. The independent
labellers are two Whispers trained on half of the recordings each and run on the other half (--vote's kappas,
roundtrip/vote.py) and the outside ones (--outside's `pseudo` labeller, roundtrip/outside.py). A kind an outside
labeller writes but the outside set cannot measure is not shipped.

Writes <hf>/agreed/train-00000.parquet (id, agreed_text, split) and <hf>/agreed/stats.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roundtrip.keep_kinds import strip  # noqa: E402
from roundtrip.tags import tags  # noqa: E402

OUTSIDE_KINDS = ("laughs", "breathes", "coughs", "sighs", "cries", "clears throat", "sniffs", "gasps")


def choose(vote: dict, outside: dict, floor: float, outside_floor: float) -> dict:
    """Per kind: its agreements and whether it ships."""
    out = {}
    for k, d in vote["kinds"].items():
        if not d.get("before"):
            continue
        held = [v for p, v in d["kappa"].items() if p.startswith("pseudo~") and v is not None]
        o = (outside.get(k) or {}).get("mean_kappa")
        best = max(held + ([o] if o is not None else []), default=0.0)
        ok = best >= floor
        if k in OUTSIDE_KINDS:
            ok = ok and o is not None and o >= outside_floor
        out[k] = {"heldout_kappa": [round(v, 3) for v in held], "outside_kappa": None if o is None else round(o, 3),
                  "ships": ok}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p1", type=Path, required=True)
    ap.add_argument("--vote", type=Path, required=True)
    ap.add_argument("--outside", type=Path, required=True)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--floor", type=float, default=0.4)
    ap.add_argument("--outside-floor", type=float, default=0.2)
    a = ap.parse_args()
    kinds = choose(json.loads(a.vote.read_text()), json.loads(a.outside.read_text())["labellers"]["pseudo"],
                   a.floor, a.outside_floor)
    keep = {k for k, v in kinds.items() if v["ships"]}
    meta = pq.read_table(a.p1 / "meta.parquet", columns=["id", "split", "tagged_text", "tagged_text_v1"])
    text = [strip(t, keep) for t in meta.column("tagged_text").to_pylist()]
    now, rows, before = Counter(), Counter(), Counter()
    with_tag = 0
    for t, t1 in zip(text, meta.column("tagged_text_v1").to_pylist()):
        c = tags(t)
        now.update(c); rows.update(set(c)); before.update(tags(t1))
        with_tag += bool(c)
    out = a.hf / "agreed"
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"id": meta.column("id"), "agreed_text": text, "split": meta.column("split")}),
                   out / "train-00000.parquet", compression="zstd")
    stats = {"rows": len(text), "rows_with_a_tag": with_tag,
             "kinds": {k: dict(kinds[k], tags=now[k], rows=rows[k], released_tags=before[k])
                       for k in sorted(keep, key=lambda k: -now[k])},
             "not_shipped": {k: v for k, v in kinds.items() if not v["ships"]},
             "settings": {"floor": a.floor, "outside_floor": a.outside_floor},
             "parquet_mib": round((out / "train-00000.parquet").stat().st_size / 2 ** 20, 1)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "not_shipped"}, indent=1))
    print("not shipped:", sorted(stats["not_shipped"]))
    print("AGREED_RELEASE_DONE")


if __name__ == "__main__":
    main()
