#!/usr/bin/env python3
"""A source's candidate tags, kept where another labeller of the same audio wrote the kind too. CPU.

    python -m roundtrip.confirm --rt $RUN/rt2 --labels r6/split_label.jsonl --outside $RUN/rt2/outside.jsonl \
        --out $RUN/rt7

For a source in a language the round trip's words cannot be matched in (text written without spaces, where
roundtrip/vote.py's word boundaries mean nothing), agreement is by row: a candidate tag stays, at its own place, if

- a recogniser that never trained on the source (--labels: stt_eval's file under <rt>/eval) wrote the same kind
  anywhere in the row, or
- an outside labeller wrote the kind in the row's recording (--outside: a jsonl of {"recording", "kinds"}, the kinds
  in Melati's names; scripts/emilia_nv_rt.py writes NVSpeech's).

A tag only the others wrote is not added: it has no place among the row's words. The pipeline's own <fast> and
<slow> spans are dropped, as everywhere after round 3. --need names the kinds a kept row must hold one of, so a source
taken for its rare sounds does not bring its common ones alone. Writes <out>/meta.parquet (the kept rows, all
`split` train, `speaker` emptied with --no-speaker so the TTS names none) and <out>/confirm.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from roundtrip.merge import parse, render
from roundtrip.tags import tags

DROP = {"fast", "slow", "loud", "soft"}


def confirm_row(text, heard, outside):
    """-> (text, [(kind, who)]): the candidate tags of `text` whose kind is in `heard` or `outside`."""
    words, points, scopes = parse(text)
    who = lambda k: "both" if k in heard and k in outside else "recogniser" if k in heard else "outside"   # noqa: E731
    ok = lambda k: k not in DROP and (k in heard or k in outside)   # noqa: E731
    pts = [(s, k) for s, k in points if ok(k)]
    scs = [(lab, a, b) for lab, a, b in scopes if ok(lab)]
    return render(words, pts, scs), [(k, who(k)) for _, k in pts] + [(lab, who(lab)) for lab, _, _ in scs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--labels", action="append", default=[], help="eval/<name>/*.jsonl under --rt")
    ap.add_argument("--outside", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--need", default="", help="comma-separated kinds: a kept row holds one of them (default: any)")
    ap.add_argument("--no-speaker", action="store_true")
    a = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    hyp = {}
    for p in a.labels:
        for line in open(a.rt / "eval" / p):
            r = json.loads(line)
            hyp[r["id"]] = set(tags(r["hyp"]))
    out_k = {}
    if a.outside:
        for line in open(a.outside):
            r = json.loads(line)
            out_k[r["recording"]] = set(r["kinds"])
    need = {k for k in a.need.split(",") if k}
    meta = pq.read_table(a.rt / "meta.parquet")
    keep, new, before, after, by = [], [], Counter(), Counter(), Counter()
    for i, rec, text in zip(meta.column("id").to_pylist(), meta.column("recording").to_pylist(),
                            meta.column("tagged_text").to_pylist()):
        before.update(k for k in tags(text) if k not in DROP)
        t, who = confirm_row(text, hyp.get(i, set()), out_k.get(rec, set()))
        got = {k for k, _ in who}
        if not got or (need and not got & need):
            keep.append(False)
            continue
        keep.append(True); new.append(t)
        after.update(k for k, _ in who); by.update(who)
    cols = [c if c != "tagged_text" else "tagged_text_v2" for c in meta.column_names]
    meta = meta.rename_columns(cols).filter(pa.array(keep)).append_column("tagged_text", pa.array(new, type=pa.string()))
    for name, val in (("split", "train"),) + ((("speaker", ""),) if a.no_speaker else ()):
        meta = meta.set_column(meta.column_names.index(name), name, pa.array([val] * meta.num_rows, type=pa.string()))
    a.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(meta, a.out / "meta.parquet")
    stats = {"rows": len(keep), "rows_a_recogniser_labelled": len(hyp), "recordings_with_outside_kinds": len(out_k),
             "kept_rows": meta.num_rows, "kept_hours": round(sum(meta.column("duration").to_pylist()) / 3600, 1),
             "need": sorted(need),
             "kinds": {k: {"candidates": before[k], "kept": after[k],
                           "by": {w: n for (k2, w), n in sorted(by.items()) if k2 == k}}
                       for k, _ in before.most_common()}}
    (a.out / "confirm.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    print("CONFIRM_DONE")


if __name__ == "__main__":
    main()
