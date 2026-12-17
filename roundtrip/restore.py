#!/usr/bin/env python3
"""Round 6's and round 8's training folders made again from what outlives them. CPU.

    python -m roundtrip.restore --rt1 $MELATI_DATA/roundtrip --confirmed roundtrip/train-00000.parquet \\
        --v4 $MELATI_DATA/yv4/rt --film-pcm $MELATI_DATA/expr/all/rt/pcm \\
        --out6 $MELATI_DATA/r8b/rt6 --out8 $MELATI_DATA/r8b/rt8

For when the round folders themselves are lost. The parts they were made of:

- podcast rows: round 1's folder (--rt1: the split, speakers, lengths, its 16 kHz audio and speech tokens) with the
  text of the dataset's `roundtrip` configuration (--confirmed), which is round 3's text, the one round 6 trained on;
- film and cartoon rows: the fourth version's vote folder (--v4, roundtrip/revote.py without --keep), whose
  `tagged_text_before` for those rows is round 6's text, and their audio (--film-pcm). Their speakers are not kept
  there, so these rows name no speaker (pack.py) and squeezed_words reads 0;
- round 8's text, the rule of the fourth version (revote.py with --keep laughs --keep breathes), from the same folder:
  its vote dropped some laughs and breaths that --keep leaves, so those go back in at their places (`keep_back`).
  The counts by set and split are what revote.json of the --keep run holds, if the rebuild is exact.

Writes <out6> and <out8>: meta.parquet, pcm/ (links), codes/ (links to --rt1's; out8's is out6's folder, so the
missing tokens are encoded once with roundtrip/encode.py), speakers.json (split.py's rule: the 16 train speakers with
the most speech at MOS 3.5 or more), and <out8>/restore.json, counts only.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from roundtrip.retext import render, tokens
from roundtrip.revote import KINDS
from roundtrip.tags import tags

KEEP = ("laughs", "breathes")


def by_place(toks):
    """{place: Counter(kind)} of the point tags of KINDS; place = words before the tag."""
    out, n = defaultdict(Counter), 0
    for t, v in toks:
        if t == "w":
            n += 1
        elif t == "p" and v in KINDS:
            out[n][v] += 1
    return out


def keep_back(before: str, after: str, keep=KEEP) -> str:
    """The vote's text as it would be with `keep`: `after` is `before` voted on without it. A tag of a kept kind the
    vote dropped goes back where it was; every other change of the vote stays."""
    if before == after:
        return after
    bt, at = tokens(before), tokens(after)
    if [v for t, v in bt if t == "w"] != [v for t, v in at if t == "w"]:
        return after                                     # the vote changes tags only; never seen
    b, a = by_place(bt), by_place(at)
    if not any(b[p][k] > a[p][k] for p in b for k in keep):
        return after
    out, n = [], 0
    left = {p: Counter({k: a[p][k] for k in KINDS}) for p in set(a) | set(b)}   # what `after` holds at each place
    add = {p: Counter({k: max(0, a[p][k] - b[p][k]) for k in KINDS}) for p in set(a) | set(b)}

    def put_adds(p):
        for k, c in add.get(p, Counter()).items():
            out.extend([("p", k)] * c)

    put_adds(0)
    for t, v in bt:
        if t == "p" and v in KINDS:
            if v in keep or left[n][v] > add[n][v]:
                left[n][v] -= 1
            else:
                continue                                 # dropped by the vote, not a kept kind
        out.append((t, v))
        if t == "w":
            n += 1
            put_adds(n)
    return render(out)


def link_dir(dst: Path, srcs):
    dst.mkdir(parents=True, exist_ok=True)
    for src in srcs:
        for f in sorted(src.iterdir()):
            d = dst / f.name
            if not d.exists() and not d.is_symlink():
                d.symlink_to(f.resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt1", type=Path, required=True)
    ap.add_argument("--confirmed", type=Path, required=True)
    ap.add_argument("--v4", type=Path, required=True)
    ap.add_argument("--film-pcm", type=Path, required=True)
    ap.add_argument("--out6", type=Path, required=True)
    ap.add_argument("--out8", type=Path, required=True)
    ap.add_argument("--speakers", type=int, default=16)
    a = ap.parse_args()

    conf = pq.read_table(a.confirmed, columns=["id", "confirmed_text"]).to_pydict()
    conf = dict(zip(conf["id"], conf["confirmed_text"]))
    rt1 = pq.read_table(a.rt1 / "meta.parquet").to_pylist()
    v4 = pq.read_table(a.v4 / "meta.parquet", columns=["id", "recording", "language", "duration", "split", "set",
                                                        "tagged_text", "tagged_text_before"]).to_pylist()
    v4c = {}
    check = defaultdict(Counter)                          # set:split as revote.json names them -> tags after
    for r in v4:
        if r["set"] in ("podcast", "film"):
            t = keep_back(r["tagged_text_before"], r["tagged_text"])
            v4c[r["id"]] = t
            c = tags(t)
            for k in KINDS:
                check[f"{r['set']}:{r['split']}"][k] += c.get(k, 0)

    spk = Counter()
    rows6, rows8, missing = [], [], Counter()
    for r in rt1:
        if r["split"] == "train" and (r["mos"] or 0) >= 3.5 and not tags(r["tagged_text"])["whisper"]:
            spk[r["speaker"]] += r["duration"]
        if r["id"] not in conf:
            missing["podcast_text"] += 1
            continue
        base = {k: r[k] for k in ("id", "recording", "speaker", "duration", "language", "split")}
        base["squeezed_words"] = r["squeezed_words"] or 0
        base["set"] = "podcast"
        rows6.append({**base, "tagged_text": conf[r["id"]]})
        if r["id"] not in v4c:
            missing["podcast_v4"] += 1
        rows8.append({**base, "tagged_text": v4c.get(r["id"], conf[r["id"]]), "tagged_text_before": conf[r["id"]]})
    for r in v4:
        if r["set"] != "film":
            continue
        base = {"id": r["id"], "recording": r["recording"], "speaker": "", "duration": r["duration"],
                "language": r["language"], "split": "test" if r["split"] == "test" else "train",
                "squeezed_words": 0, "set": "film"}
        rows6.append({**base, "tagged_text": r["tagged_text_before"]})
        rows8.append({**base, "tagged_text": v4c[r["id"]], "tagged_text_before": r["tagged_text_before"]})

    speakers = [s for s, _ in spk.most_common(a.speakers)]
    for out, rows in ((a.out6, rows6), (a.out8, rows8)):
        out.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), out / "meta.parquet")
        link_dir(out / "pcm", [a.rt1 / "pcm", a.film_pcm])
        (out / "speakers.json").write_text(json.dumps(speakers, indent=1))
    link_dir(a.out6 / "codes", [a.rt1 / "codes"])
    if not (a.out8 / "codes").exists():
        (a.out8 / "codes").symlink_to((a.out6 / "codes").resolve())

    def count(rows):
        by = {}
        for r in rows:
            b = by.setdefault(f"{r['set']}:{r['split']}", {"rows": 0, "hours": 0.0, "tags": Counter()})
            b["rows"] += 1; b["hours"] += r["duration"] / 3600; b["tags"].update(tags(r["tagged_text"]))
        return {s: {"rows": b["rows"], "hours": round(b["hours"], 1),
                    "tags": {k: v for k, v in b["tags"].most_common() if v}} for s, b in sorted(by.items())}

    rep = {"missing": dict(missing), "speakers": len(speakers),
           "round6": count(rows6), "round8": count(rows8),
           "v4c_check": {s: dict(c) for s, c in sorted(check.items())},
           "changed": sum(r["tagged_text"] != r["tagged_text_before"] for r in rows8)}
    (a.out8 / "restore.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    print("RESTORE_DONE")


if __name__ == "__main__":
    main()
