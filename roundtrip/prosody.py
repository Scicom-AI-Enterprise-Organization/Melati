#!/usr/bin/env python3
"""Per row, how fast and how loud it is spoken: the measurements behind whole-utterance delivery tags. CPU.

    python -m roundtrip.prosody --work $MELATI_DATA/pack/work --hf $MELATI_DATA/pack/hf --rt $MELATI_DATA/roundtrip \
        --out $MELATI_DATA/roundtrip2/prosody.parquet

- `syl_rate`: syllables a second of speech (melati.gaps.syllables over the row's aligned words; speech time is the
  words' own time plus the silences between them under 0.25 s, so a pause does not make a row slow).
- `speech_s`: that speech time.
- `loud_db`: the row's level, the mean power of its loudest half of 20 ms frames in its 16 kHz copy (roundtrip/pcm.py),
  so its pauses and its quiet consonants do not count.

The fast/slow spans the pipeline writes compare a stretch with its own segment, and the round trip found neither model
can learn them. A row read against every row of its language, and a level against its own speaker's, are what
roundtrip/merge.py --prosody turns into <fast>/<slow> and <loud>/<soft> around the whole row.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ARGS = None


def init(args):
    global ARGS
    ARGS = args


def one(rec_id):
    from melati.gaps import syllables
    from melati.pipeline import export_rows

    cfg = {"fixed_cuts": ARGS["cuts"].get(rec_id, {})}
    out = []
    for row, _ in export_rows(Path(ARGS["work"]), {"id": rec_id}, cfg, audio=False):
        w = [x for x in json.loads(row["annotation"])["words"] if x["text"].strip()]
        speech = sum(x["end"] - x["start"] for x in w)
        speech += sum(b["start"] - a["end"] for a, b in zip(w, w[1:]) if 0 < b["start"] - a["end"] < 0.25)
        syl = sum(syllables(x["text"]) for x in w if not x.get("filler"))
        loud = None
        loc = ARGS["pcm"].get(row["id"])
        if loc:
            p, off, n = loc
            x = np.memmap(p, dtype=np.int16, mode="r")[off:off + n].astype(np.float32) / 32768
            f = len(x) // 320
            if f >= 10:
                e = (x[:f * 320].reshape(f, 320) ** 2).mean(1)
                top = np.sort(e)[f // 2:]
                loud = round(float(10 * np.log10(top.mean() + 1e-10)), 2)
        out.append((row["id"], round(syl / speech, 3) if speech > 0 else None, round(speech, 3), loud))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--rt", type=Path, required=True, help="holds pcm/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=120)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    cuts = {}
    for p in sorted((a.hf / "data").glob("train-*.parquet")):
        t = pq.read_table(p, columns=["id", "recording", "start", "end"]).to_pydict()
        for i, rec, s, e in zip(t["id"], t["recording"], t["start"], t["end"]):
            cuts.setdefault(rec, {})[i] = [s, e]
    pcm = {}
    for j in sorted((a.rt / "pcm").glob("*.json")):
        idx = json.load(open(j))
        for rid, off, n in zip(idx["ids"], idx["offsets"], idx["lengths"]):
            pcm[rid] = (str(a.rt / "pcm" / f"{j.stem}.bin"), off, n)
    recs = sorted(cuts)[:a.limit or None]
    rows = []
    with ProcessPoolExecutor(a.procs, initializer=init,
                             initargs=({"cuts": cuts, "work": str(a.work), "pcm": pcm},)) as ex:
        for k, r in enumerate(ex.map(one, recs, chunksize=8), 1):
            rows += r
            if k % 2000 == 0:
                print(f"{k}/{len(recs)}", flush=True)
    ids, rate, speech, loud = zip(*rows)
    pq.write_table(pa.table({"id": list(ids), "syl_rate": list(rate), "speech_s": list(speech),
                             "loud_db": list(loud)}), a.out)
    r = np.array([x for x in rate if x], np.float32)
    print(f"{len(rows)} rows; syllables a second: median {np.median(r):.2f}, 5th {np.percentile(r, 5):.2f}, "
          f"95th {np.percentile(r, 95):.2f}")
    print("PROSODY_DONE")


if __name__ == "__main__":
    main()
