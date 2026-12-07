#!/usr/bin/env python3
"""The released rows' tags as the round trip confirmed them, as a third configuration of the dataset. CPU.

    python scripts/roundtrip_release.py --rt $MELATI_DATA/roundtrip3 --prosody $MELATI_DATA/roundtrip2/prosody.parquet \
        --hf $MELATI_DATA/pack/hf

Writes <hf>/roundtrip/train-00000.parquet, one row a released segment, joined to the segments by `id`:

    confirmed_text   the segment's words with the tags that a recogniser which never trained on the recording wrote
                     too (roundtrip/merge.py: the same kind at the same place), and <fast>/<slow>, <loud>/<soft>
                     around a whole row from the two measurements below. A row whose second transcript was too far
                     from its first keeps its words and no confirmed tag.
    syllable_rate    syllables a second of speech (roundtrip/prosody.py)
    level_db         the row's level in dB, the mean power of its loudest half of 20 ms frames
    split            train or test: the round trip's own split, by recording

and <hf>/roundtrip/stats.json, the counts scripts/dataset_card.py prints. No audio is read or written.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roundtrip.tags import tags  # noqa: E402

DELIVERY = ("fast", "slow", "loud", "soft")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True, help="roundtrip/merge.py's folder")
    ap.add_argument("--prosody", type=Path, required=True)
    ap.add_argument("--hf", type=Path, required=True)
    a = ap.parse_args()
    meta = pq.read_table(a.rt / "meta.parquet", columns=["id", "split", "tagged_text", "tagged_text_v2"])
    pr = pq.read_table(a.prosody)
    rate = dict(zip(pr.column("id").to_pylist(), pr.column("syl_rate").to_pylist()))
    loud = dict(zip(pr.column("id").to_pylist(), pr.column("loud_db").to_pylist()))
    ids = meta.column("id").to_pylist()
    text = meta.column("tagged_text").to_pylist()
    tagc, rowc, before = Counter(), Counter(), Counter()
    with_tag = 0
    for t, t2 in zip(text, meta.column("tagged_text_v2").to_pylist()):
        c = tags(t)
        tagc.update(c); rowc.update(set(c)); before.update(tags(t2))
        with_tag += bool(c)
    out = a.hf / "roundtrip"
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"id": ids, "confirmed_text": text,
                             "syllable_rate": pa.array([rate.get(i) for i in ids], type=pa.float32()),
                             "level_db": pa.array([loud.get(i) for i in ids], type=pa.float32()),
                             "split": meta.column("split")}), out / "train-00000.parquet", compression="zstd")
    mg = json.loads((a.rt / "merge.json").read_text())
    splits = Counter(meta.column("split").to_pylist())
    stats = {"rows": len(ids), "test_rows": splits["test"], "rows_with_a_tag": with_tag,
             "far_from_reference": mg["far_from_reference"],
             "kinds": {k: {"tags": tagc[k], "rows": rowc[k], "candidates": before[k]}
                       for k, _ in tagc.most_common() if k not in DELIVERY},
             "dropped": sorted(k for k in before if not tagc[k] and k not in DELIVERY),
             "delivery": {k: rowc[k] for k in DELIVERY}, "settings": mg["settings"],
             "parquet_mib": round((out / "train-00000.parquet").stat().st_size / 2 ** 20, 1)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print("ROUNDTRIP_RELEASE_DONE")


if __name__ == "__main__":
    main()
