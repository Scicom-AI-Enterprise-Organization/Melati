#!/usr/bin/env python3
"""Is a tag the speaker's or the moment's? Per kind, how far a speaker's other rows predict it, and whether the
round trip returns it more in the voices that carry it in training. CPU.

    python -m roundtrip.by_voice --rt $MELATI_DATA/roundtrip4 --eval ft --gen ft_tagged \
        --out $MELATI_DATA/roundtrip4/eval/by_voice.json

The TTS is given the voice (`melati_<speaker>`) beside the text. A tag its speaker wears on most rows tells it nothing
the voice has not: it can learn the voice and ignore the tag, and in a voice that never wore the tag it has nothing
to perform. For every kind over the train rows:
- `row_rate`: the share of rows holding it;
- `own_speaker_rate`: for a row holding it, the share of the same speaker's OTHER rows holding it (speakers of 20
  rows or more). Equal to `row_rate` when the tag has nothing to do with who speaks, 1 when it is the voice's own;
- `lift`: the second over the first;
- `from_speakers_over_half`: the share of its rows whose speaker wears it on over half their other rows.
And for the round trip (--eval, --gen): per kind, rows given the tag and rows where it came back, split by whether
the voice that spoke them carries the kind in training at or over the kind's `row_rate`. --plain names the same rows
spoken with no tag: how often the kind is written there anyway (`unasked`), which is the voice's own doing.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from roundtrip.tags import KINDS, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--eval", default=None, help="the STT's name under <rt>/eval")
    ap.add_argument("--gen", action="append", default=[], help="a generation scored there, with roundtrip.jsonl's voices")
    ap.add_argument("--plain", action="append", default=[], help="per --gen, the same rows spoken with no tag")
    ap.add_argument("--rows", action="append", default=[], help="per --gen, its rows file (roundtrip.jsonl)")
    ap.add_argument("--min-rows", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq

    t = pq.read_table(a.rt / "meta.parquet", columns=["speaker", "split", "tagged_text"]).to_pydict()
    n, has = Counter(), defaultdict(Counter)
    for spk, split, text in zip(t["speaker"], t["split"], t["tagged_text"]):
        if split != "train":
            continue
        n[spk] += 1
        for k in set(tags(text or "")):
            has[k][spk] += 1
    rows = sum(n.values())
    out = {"train_rows": rows, "speakers": len(n), "kinds": {}, "round_trip": {}}
    for k in KINDS:
        tot = sum(has[k].values())
        if not tot:
            continue
        num = den = over = 0
        for spk, c in has[k].items():
            if n[spk] < a.min_rows:
                continue
            own = (c - 1) / (n[spk] - 1)
            num += c * own; den += c; over += c * (own > 0.5)
        rate = tot / rows
        out["kinds"][k] = {"rows": tot, "row_rate": round(rate, 4),
                           "own_speaker_rate": round(num / den, 4) if den else None,
                           "lift": round(num / den / rate, 1) if den else None,
                           "from_speakers_over_half": round(over / den, 4) if den else None}
    for j, g in enumerate(a.gen):
        rows_file = a.rows[j] if j < len(a.rows) else "roundtrip.jsonl"
        voice = {json.loads(x)["id"]: json.loads(x)["voice"] for x in open(a.rt / rows_file)}
        unasked = {}
        if j < len(a.plain):
            for line in open(a.rt / "eval" / a.eval / f"gen_{a.plain[j]}.jsonl"):
                r = json.loads(line)
                unasked[r["id"]] = set(tags(r["hyp"]))
        res = defaultdict(lambda: {"voice_has": [0, 0, 0], "voice_lacks": [0, 0, 0]})
        for line in open(a.rt / "eval" / a.eval / f"gen_{g}.jsonl"):
            r = json.loads(line)
            v = voice.get(r["id"])
            if v is None:
                continue
            ref, hyp = set(tags(r["ref"])), set(tags(r["hyp"]))
            for k in ref:
                if k not in out["kinds"]:
                    continue
                side = "voice_has" if has[k][v] / max(n[v], 1) >= out["kinds"][k]["row_rate"] else "voice_lacks"
                res[k][side][0] += 1; res[k][side][1] += k in hyp; res[k][side][2] += k in unasked.get(r["id"], ())
        out["round_trip"][g] = {
            k: {s: {"given": x[0], "returned": x[1], "share": round(x[1] / x[0], 3) if x[0] else None,
                    "unasked": round(x[2] / x[0], 3) if x[0] and unasked else None}
                for s, x in v.items()} for k, v in sorted(res.items())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for k, v in out["kinds"].items():
        print(f"{k:14s} rows {v['rows']:7d} rate {v['row_rate']:.4f} own-speaker {v['own_speaker_rate']} "
              f"lift {v['lift']} from speakers over half {v['from_speakers_over_half']}")
    for g, by in out["round_trip"].items():
        print("==", g)
        for k, v in by.items():
            h, l = v["voice_has"], v["voice_lacks"]
            print(f"  {k:14s} voice has it {h['returned']:4d}/{h['given']:4d} ({h['share']}, unasked {h['unasked']})   "
                  f"voice lacks it {l['returned']:4d}/{l['given']:4d} ({l['share']}, unasked {l['unasked']})")
    print("BY_VOICE_DONE")


if __name__ == "__main__":
    main()
