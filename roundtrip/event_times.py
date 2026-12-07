#!/usr/bin/env python3
"""Where in a row's audio each of its point tags is: the times behind the TTS's event-weighted loss. CPU.

    python -m roundtrip.event_times --rt $MELATI_DATA/roundtrip6 --hf $MELATI_DATA/pack/hf --hf $MELATI_DATA/expr/all/hf \
        --out $MELATI_DATA/roundtrip6/event_times.parquet

A point tag ([laughs], [coughs], [pause]) sits between two words of the row's text, and the released rows hold every
word's time (the `annotation` column), so the sound is in the gap between those two words: from the end of the word
before it to the start of the word after it, --pad wider on each side, at most --max-s long, at least --min-s. A tag
before the first word starts at the row's start; one after the last word ends at the row's end. The round trip's
tags were drawn again after the release (candidates, merge, vote) but its words were not, so a row is used only
where its text has as many words as its annotation, or, in a language written without spaces, where the letters
before each tag end on one of the annotation's words; the others get no window.

Writes --out (id, t0, t1, kind: one list entry a tag, seconds from the row's start) and <out>.json, the counts.
`roundtrip/pack.py --events` turns the windows into spans of speech tokens.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from roundtrip.merge import parse

WANT = None


def init(want):
    global WANT
    WANT = want


def shard(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["id", "duration", "annotation"])
    out = []
    for i, dur, ann in zip(t.column("id").to_pylist(), t.column("duration").to_pylist(), t.column("annotation").to_pylist()):
        if i in WANT:
            w = [(x["start"], x["end"], len("".join(x["text"].split()))) for x in json.loads(ann)["words"] if x["text"].strip()]
            out.append((i, dur, w))
    return out


def windows(text, word_times, duration, pad=0.1, max_s=4.0, min_s=0.2):
    """-> [(t0, t1, kind)] for the point tags of `text`, or None where its words are not the annotation's."""
    words, points, _ = parse(text)
    if len(words) != len(word_times):
        # text without spaces between words: a tag's place is the annotation word its letters so far end on
        if any(len(w) < 3 for w in word_times):
            return None
        ends = {0: 0}
        for j, w in enumerate(word_times, 1):
            ends[max(ends) + w[2]] = j
        before, at = 0, [0]
        for w in words:
            before += len(w)
            at.append(ends.get(before))
        if before != max(ends) or any(at[slot] is None for slot, _ in points):
            return None
        points = [(at[slot], kind) for slot, kind in points]
        words = word_times
    out = []
    for slot, kind in points:
        t0 = word_times[slot - 1][1] - pad if slot > 0 else 0.0
        t1 = word_times[slot][0] + pad if slot < len(words) else duration
        if t1 - t0 < min_s:                              # the aligner can end a word after the next has begun
            mid = (t0 + t1) / 2
            t0, t1 = mid - min_s / 2, mid + min_s / 2
        t0 = max(0.0, t0)
        t1 = min(duration, max(t1, t0 + min_s), t0 + max_s)
        out.append((round(t0, 3), round(t1, 3), kind))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--hf", type=Path, action="append", required=True, help="a packed dataset whose data/ holds the rows")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pad", type=float, default=0.1)
    ap.add_argument("--max-s", type=float, default=4.0)
    ap.add_argument("--min-s", type=float, default=0.2)
    ap.add_argument("--procs", type=int, default=48)
    a = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    meta = pq.read_table(a.rt / "meta.parquet", columns=["id", "tagged_text", "split"]).to_pylist()
    text = {r["id"]: r["tagged_text"] for r in meta if r["split"] == "train" and "[" in r["tagged_text"]}
    files = [p for hf in a.hf for p in sorted((hf / "data").glob("*.parquet"))]
    ids, t0s, t1s, kinds = [], [], [], []
    n, miss, per, width = 0, 0, Counter(), Counter()
    with ProcessPoolExecutor(a.procs, initializer=init, initargs=(set(text),)) as ex:
        for k, rows in enumerate(ex.map(shard, files), 1):
            for i, dur, wt in rows:
                n += 1
                w = windows(text[i], wt, dur, a.pad, a.max_s, a.min_s)
                if w is None:
                    miss += 1
                    continue
                if w:
                    ids.append(i); t0s.append([x[0] for x in w]); t1s.append([x[1] for x in w]); kinds.append([x[2] for x in w])
                    for x0, x1, kd in w:
                        per[kd] += 1; width[kd] += x1 - x0
            if k % 100 == 0:
                print(f"{k}/{len(files)} shards", flush=True)
    pq.write_table(pa.table({"id": ids, "t0": pa.array(t0s, type=pa.list_(pa.float32())),
                             "t1": pa.array(t1s, type=pa.list_(pa.float32())), "kind": kinds}), a.out)
    stats = {"train_rows_with_a_point_tag": len(text), "found_in_the_shards": n, "words_differ": miss, "rows_with_windows": len(ids),
             "windows": dict(per.most_common()), "mean_seconds": {k: round(width[k] / per[k], 3) for k, _ in per.most_common()},
             "settings": {"pad": a.pad, "max_s": a.max_s, "min_s": a.min_s}}
    Path(str(a.out) + ".json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    print("EVENT_TIMES_DONE")


if __name__ == "__main__":
    main()
