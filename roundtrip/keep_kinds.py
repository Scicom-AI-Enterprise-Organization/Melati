#!/usr/bin/env python3
"""A round's tags restricted to the kinds two independent labellers agree on (roundtrip/kappa.py at or over a floor).
CPU.

    python -m roundtrip.keep_kinds --rt $MELATI_DATA/roundtrip3 --kappa $MELATI_DATA/roundtrip2/kappa.json \
        --floor 0.4 --out $MELATI_DATA/roundtrip4 [--rows roundtrip_r2.jsonl --inserted inserted.jsonl]

Every other kind's tags are removed from `tagged_text` (the text before is kept as `tagged_text_all`), so the TTS and
the STT train only on kinds whose labels are consistent with their audio. A kind kappa.json never measured (a tag
added by a rule after the cross-fold labels, such as loud or soft) is left out too, unless --extra names it. --rows files (round-trip rows
from an earlier round) are copied with the same kinds removed from their reference; --inserted files keep only the
rows that insert a kept kind. Writes <out>/meta.parquet and <out>/kinds.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from roundtrip.merge import parse, render
from roundtrip.tags import tags


def strip(text, keep):
    words, points, scopes = parse(text)
    return render(words, [p for p in points if p[1] in keep], [s for s in scopes if s[0] in keep])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--kappa", type=Path, required=True)
    ap.add_argument("--floor", type=float, default=0.4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", default="", help="kinds kept whatever their kappa, comma-separated: delivery tags an STT "
                    "cannot check, verified on the audio instead (roundtrip/delivery_check.py)")
    ap.add_argument("--rows", action="append", default=[], help="a round-trip rows file under --rt to copy, stripped")
    ap.add_argument("--inserted", action="append", default=[], help="an inserted-tags file under --rt to filter")
    a = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    k = json.loads(a.kappa.read_text())["kinds"]
    keep = {kind for kind, v in k.items() if v["kappa"] is not None and v["kappa"] >= a.floor}
    extra = {x.strip() for x in a.extra.split(",") if x.strip()}
    keep |= extra
    meta = pq.read_table(a.rt / "meta.parquet")
    old = meta.column("tagged_text").to_pylist()
    new = [strip(t, keep) if t else t for t in old]
    before, after = Counter(), Counter()
    for t0, t1 in zip(old, new):
        before.update(tags(t0 or "")); after.update(tags(t1 or ""))
    i = meta.column_names.index("tagged_text")
    meta = meta.set_column(i, "tagged_text", pa.array(new)).append_column("tagged_text_all", pa.array(old))
    a.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(meta, a.out / "meta.parquet")
    for name in a.rows:
        with open(a.out / name, "w") as f:
            for line in open(a.rt / name):
                r = json.loads(line)
                r["tagged_text"] = strip(r["tagged_text"], keep)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name in a.inserted:
        with open(a.out / name, "w") as f:
            for line in open(a.rt / name):
                if json.loads(line)["kind"] in keep:
                    f.write(line)
    stats = {"floor": a.floor, "kept": sorted(keep - extra, key=lambda x: -k[x]["kappa"]), "extra": sorted(extra),
             "dropped": {kind: v["kappa"] for kind, v in k.items() if kind not in keep and before[kind]},
             "unmeasured_dropped": sorted(x for x in before if x not in k and x not in extra),
             "tags_before": dict(before.most_common()), "tags_after": dict(after.most_common())}
    (a.out / "kinds.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({x: stats[x] for x in ("kept", "extra", "unmeasured_dropped", "tags_after")}, indent=1))
    print("KEEP_KINDS_DONE")


if __name__ == "__main__":
    main()
