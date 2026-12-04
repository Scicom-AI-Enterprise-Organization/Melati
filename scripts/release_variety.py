#!/usr/bin/env python3
"""Choose the recordings of a small release so that its sounds are as varied as the processed recordings allow.

Podcasts are speech: over a random handful of recordings the `sounds` column says Speech, Music and little else, and
the rarer AudioSet labels (a dog, a siren, rain, clapping) sit in a few recordings each. This reads every shard's
columns (not the audio), counts for each recording the rows that hold each thing a reader may look for, and picks
recordings one at a time, each the one that adds most to

    the sum over those things of log(1 + rows holding it in the recordings picked so far), and 3 for having it at all,

divided by the square root of the recording's hours (--per-hour), so a label nobody has yet is worth more than the
hundredth row of music, and an hour of talk with one bark in it less than five minutes with the same bark. The things counted: every AudioSet label the
tagger hears at --min-p or more (Speech left out, it is on nearly every row), every sound tag written in the tagged
text, every non-verbal tag and whispering, and every emotion scope. RUNS ON THE BOX.

    python scripts/release_variety.py --hf $D/hf --recordings 320 --out $D/sample/selection.json \\
        [--drop-ids $D/out/release_text_check.json] [--cache $D/sample/variety_scan.json]

--drop-ids leaves the rows a check found wrong out of the counts (scripts/release_text_check.py's output, or a JSON
list of ids). A recording that is another recording's audio again (the shorter of two that share long transcripts word
for word) is never picked; they are listed in the output as `repeated`. --report prints what several sizes would hold
and writes nothing.
"""
import argparse
import heapq
import json
import math
import re
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

COLS = ["id", "recording", "duration", "sounds", "tagged_text", "text", "n_laughs", "n_breaths", "n_coughs",
        "n_sniffs", "n_throat_clears", "whispered", "source_title", "youtube_id"]
NONVERBAL = {"n_laughs": "laughs", "n_breaths": "breathes", "n_coughs": "coughs", "n_sniffs": "sniffs",
             "n_throat_clears": "clears throat"}
EMOTIONS = ("happy", "sad", "angry", "surprised", "fearful")
POINT = re.compile(r"\[([^\[\]<>]+)\]")
NOT_SOUND = set(NONVERBAL.values()) | {"hesitates"}
LONG = 40                                   # characters: a transcript long enough to be said once
FIRST = 3.0                                 # what the first row of a thing is worth, beside the logarithm of its rows


def drop_ids(path):
    """The ids to leave out: a JSON list, or release_text_check.py's output."""
    if not path:
        return set()
    d = json.loads(Path(path).read_text())
    rows = d if isinstance(d, list) else d["rows_whose_text_is_not_their_clip"]
    return {r if isinstance(r, str) else r["id"] for r in rows}


def scan(job):
    """One shard -> {recording: {rows, seconds, title, youtube_id, things: {thing: rows}, long: [text hashes]}}."""
    import pyarrow.parquet as pq
    path, min_p, drop = job
    out = {}
    for r in pq.read_table(path, columns=COLS).to_pylist():
        if r["id"] in drop:
            continue
        o = out.setdefault(r["recording"], {"rows": 0, "seconds": 0.0, "title": r["source_title"],
                                            "youtube_id": r["youtube_id"], "things": Counter(), "long": []})
        o["rows"] += 1
        o["seconds"] += r["duration"]
        things = {f"sound:{s['label']}" for s in r["sounds"] or [] if s["p"] >= min_p and s["label"] != "Speech"}
        tagged = r["tagged_text"] or ""
        things |= {f"tag:{k}" for k in POINT.findall(tagged) if k not in NOT_SOUND}
        things |= {f"nonverbal:{name}" for col, name in NONVERBAL.items() if r[col]}
        things |= {f"emotion:{e}" for e in EMOTIONS if f"<{e}>" in tagged}
        if r["whispered"]:
            things.add("nonverbal:whisper")
        o["things"].update(things)
        t = (r["text"] or "").strip()
        if len(t) >= LONG:
            o["long"].append(zlib.crc32(t.encode()))
    return out


def repeated(recs):
    """Recordings that are another's audio again: of two that share three or more long transcripts word for word, a
    fifth or more of the shorter one's, the shorter. -> {the copy: the recording it repeats}."""
    where = defaultdict(set)
    for k, o in recs.items():
        for h in o["long"]:
            where[h].add(k)
    share = Counter()
    for ks in where.values():
        if 2 <= len(ks) <= 4:
            ks = sorted(ks)
            share.update((a, b) for i, a in enumerate(ks) for b in ks[i + 1:])
    out = {}
    for (a, b), n in share.items():
        if n >= 3 and n / max(1, min(len(recs[a]["long"]), len(recs[b]["long"]))) >= 0.2:
            copy, kept = (a, b) if recs[a]["seconds"] <= recs[b]["seconds"] else (b, a)
            out[copy] = kept
    return out


def pick(recs, n, skip=(), per_hour=0.5):
    """Greedy, lazily: the gain of a recording only falls as others are picked, so one whose gain, counted again, is
    still the largest is the best. The gain is divided by the recording's hours to the power `per_hour`: 0 asks what a
    recording adds (and picks the longest), 1 what an hour of audio adds (and picks the shortest).
    -> the recordings in the order picked."""
    have, chosen = Counter(), []
    worth = lambda c: math.log1p(c) + (FIRST if c else 0.0)  # noqa: E731
    cost = {k: max(recs[k]["seconds"] / 3600, 1 / 60) ** per_hour for k in recs}

    def gain(k):
        return sum(worth(have[t] + c) - worth(have[t]) for t, c in recs[k]["things"].items()) / cost[k]

    heap = [(-gain(k), k) for k in recs if k not in skip]
    heapq.heapify(heap)
    while heap and len(chosen) < n:
        _, k = heapq.heappop(heap)
        g = gain(k)
        if heap and g < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-g, k))
            continue
        chosen.append(k)
        have.update(recs[k]["things"])
    return chosen


def summary(recs, ks):
    """What a set of recordings holds."""
    things = Counter()
    for k in ks:
        things.update(recs[k]["things"])
    sounds = {t[6:]: c for t, c in things.items() if t.startswith("sound:")}
    tot = sum(sounds.values())
    ent = -sum(c / tot * math.log(c / tot) for c in sounds.values()) if tot else 0.0
    rows = sum(recs[k]["rows"] for k in ks)
    return {"recordings": len(ks), "rows": rows, "hours": round(sum(recs[k]["seconds"] for k in ks) / 3600, 1),
            "audioset_labels": len(sounds), "audioset_labels_in_5_rows": sum(c >= 5 for c in sounds.values()),
            "audioset_labels_in_20_rows": sum(c >= 20 for c in sounds.values()),
            # as many labels, all equally common, would be as varied as these (the exponential of their entropy)
            "audioset_labels_effective": round(math.exp(ent), 1),
            "label_rows_per_100_rows": round(100 * tot / max(1, rows), 1),
            "sound_tags": len([t for t in things if t.startswith("tag:")]),
            "sound_tag_rows": sum(c for t, c in things.items() if t.startswith("tag:")),
            "things": dict(things.most_common())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True, help="the downloaded dataset repo (data/train-*.parquet)")
    ap.add_argument("--recordings", type=int, default=320)
    ap.add_argument("--min-p", type=float, default=0.5, help="a label is heard at this probability or more")
    ap.add_argument("--per-hour", type=float, default=0.5, help="divide a recording's gain by its hours to this power")
    ap.add_argument("--drop-ids", default=None)
    ap.add_argument("--cache", type=Path, default=None, help="keep the scan here, and read it back")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--report", type=int, nargs="*", default=None, help="print what these sizes would hold, write nothing")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.cache and a.cache.exists():
        recs = json.loads(a.cache.read_text())
    else:
        files, drop, recs = sorted((a.hf / "data").glob("train-*.parquet")), drop_ids(a.drop_ids), {}
        with ProcessPoolExecutor(a.workers) as ex:
            for i, part in enumerate(ex.map(scan, [(str(f), a.min_p, drop) for f in files]), 1):
                for k, o in part.items():                       # a recording sits in one shard
                    recs[k] = o
                if i % 20 == 0 or i == len(files):
                    print(f"[variety] {i}/{len(files)} shards, {len(recs)} recordings", flush=True)
        if a.cache:
            a.cache.parent.mkdir(parents=True, exist_ok=True)
            a.cache.write_text(json.dumps(recs))
    copies = repeated(recs)
    everything = summary(recs, list(recs))
    print(f"[variety] every recording: {json.dumps({k: v for k, v in everything.items() if k != 'things'})}")
    print(f"[variety] {len(copies)} recordings repeat another")
    rnd = sorted(recs, key=lambda k: zlib.crc32(k.encode()))        # a fixed shuffle: what a chance pick would hold
    for n in a.report or []:
        ks = pick(recs, n, skip=copies, per_hour=a.per_hour)
        for name, s in (("picked", summary(recs, ks)), ("chance", summary(recs, rnd[:n]))):
            print(f"[variety] {n:>4} {name}: {json.dumps({k: v for k, v in s.items() if k != 'things'})}")
    if a.report is not None:
        return
    ks = pick(recs, a.recordings, skip=copies, per_hour=a.per_hour)
    got, chance = summary(recs, ks), summary(recs, rnd[:a.recordings])
    out = {"recordings": sorted(ks), "picked_in_order": ks, "min_p": a.min_p, "per_hour": a.per_hour,
           "of": {k: v for k, v in everything.items() if k != "things"}, "holds": got,
           "by_chance": {k: v for k, v in chance.items() if k != "things"}, "everything": everything["things"],
           "repeated": copies,
           "repeated_holds": {"recordings": len(copies), "segments": sum(recs[k]["rows"] for k in copies),
                              "hours": round(sum(recs[k]["seconds"] for k in copies) / 3600, 2)},
           "titles": {k: {"title": recs[k]["title"], "youtube_id": recs[k]["youtube_id"], "rows": recs[k]["rows"],
                          "hours": round(recs[k]["seconds"] / 3600, 2)} for k in ks}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[variety] picked: {json.dumps({k: v for k, v in got.items() if k != 'things'})}")
    print(f"[variety] chance: {json.dumps(out['by_chance'])}")
    print(f"-> {a.out}\nVARIETY_DONE")


if __name__ == "__main__":
    main()
