#!/usr/bin/env python3
"""Do the release's sighs, gasps, crying and shouting mark real sounds? Two synthesisers say. CPU.

scripts/confirm_sounds.py tags these kinds only where the AudioSet taggers and a held-out tag-writing Whisper agree.
No person checked the result. So two TTS fine-tunes are trained from the released model on the same rows and audio:
one on the release's text, one on the same text with the four kinds removed. If a tag marks its sound at its place,
only the first learns to make the sound when asked; if the tags fall at random, the two do the same.

    python -m roundtrip.confirm_rt --base $MELATI_DATA/roundtrip --pack <the release's pack> --out $MELATI_DATA/rtc

--base is round 1's folder (the release's rows, their split, pcm and NeuCodec codes, cut as the first release cut
them). A row keeps its codes only if the new pack cut it the same (a confirmed tag can widen a cut). Writes:

    <out>/tagged/meta.parquet   train: every train row whose new text holds one of the kinds, and --mix others at
                                random (the new text); test: every test row (the new text), for roundtrip/pick.py
    <out>/plain/meta.parquet    the same rows, the four kinds removed from every text
    codes, pcm                  links to --base's, in both
    <out>/build.json            the counts

Then roundtrip/pick.py --kinds on <out>/tagged, roundtrip/pack.py and tts_train.py on each, and both synthesisers
speak <out>/tagged's rows.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

KINDS = ("sighs", "gasps", "cries", "shout")
POINT = re.compile(r"\s*\[(sighs|gasps|cries)\]")
SCOPE = re.compile(r"</?shout>")


def strip(text: str) -> str:
    """The text with the four kinds removed (a shout scope keeps its words)."""
    return re.sub(r"\s+", " ", SCOPE.sub("", POINT.sub("", text))).strip()


def has(text: str) -> set:
    return {k for k in KINDS if (f"<{k}>" if k == "shout" else f"[{k}]") in text}


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True, help="the release's pack: data/*.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mix", type=int, default=60000, help="train rows without the kinds, at random")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    new = {}
    for p in sorted((a.pack / "data").glob("*.parquet")):
        t = pq.read_table(p, columns=["id", "tagged_text", "duration"])
        new.update(zip(t.column("id").to_pylist(), zip(t.column("tagged_text").to_pylist(),
                                                       t.column("duration").to_pylist())))
    base = pq.read_table(a.base / "meta.parquet").to_pylist()
    rows, moved, gone = [], 0, 0
    for r in base:
        if r["id"] not in new:
            gone += 1
            continue
        text, dur = new[r["id"]]
        if abs(dur - r["duration"]) > 0.002:
            moved += 1
            continue
        rows.append({**r, "tagged_text": text})
    rng = random.Random(a.seed)
    tagged = [r for r in rows if r["split"] == "train" and has(r["tagged_text"])]
    others = [r for r in rows if r["split"] == "train" and not has(r["tagged_text"])]
    keep = tagged + rng.sample(others, min(a.mix, len(others))) + [r for r in rows if r["split"] == "test"]
    count = Counter()
    for r in keep:
        for k in has(r["tagged_text"]):
            count[(r["split"], k)] += 1
    for name, fn in (("tagged", lambda s: s), ("plain", strip)):
        d = a.out / name
        d.mkdir(parents=True, exist_ok=True)
        out = [{**r, "tagged_text": fn(r["tagged_text"]) if r["split"] == "train" else r["tagged_text"]} for r in keep]
        pq.write_table(pa.Table.from_pylist(out), d / "meta.parquet")
        for link in ("codes", "pcm"):
            if not (d / link).exists():
                (d / link).symlink_to((a.base / link).resolve())
    stats = {"base_rows": len(base), "not_in_pack": gone, "cut_moved": moved, "train_with_kinds": len(tagged),
             "train_mix": min(a.mix, len(others)), "test_rows": sum(1 for r in keep if r["split"] == "test"),
             "rows_with_kind": {f"{s}/{k}": n for (s, k), n in sorted(count.items())}}
    (a.out / "build.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
