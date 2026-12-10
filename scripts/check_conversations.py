#!/usr/bin/env python3
"""Check the conversation rows of a packed release against themselves and against the segment rows they are made of.
RUNS ON THE BOX.

    python scripts/check_conversations.py --hf $MELATI_DATA/conv/hf [--audio 200]

Every row: its text and tagged text are what its annotation renders to, its turns share out its words in order and
no two turns in a row are one speaker's, every time lies inside the row, its counts are its annotation's, and each
segment it names is a row of the `default` configuration, in the same recording, whose words are in the conversation
in the same order. --audio decodes that many rows and compares the audio's length with the row's duration. Prints
CONVERSATIONS_OK or the first rows that fail each check.
"""
import argparse
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def faults(r, seg_words, cfg):
    from melati.conversation import is_piece, text_of
    from melati.tags import well_formed
    ann, bad = json.loads(r["annotation"]), []
    words, turns, dur = ann["words"], ann["turns"], r["duration"]
    if text_of(ann) != r["tagged_text"] or text_of(ann, tags=False) != r["text"]:
        bad.append("text is not the annotation's")
    if not all(well_formed(line.split("|>", 1)[1]) for line in r["tagged_text"].split("\n")):
        bad.append("a turn's tags do not close")
    if [i for t in turns for i in range(t["first"], t["last"] + 1)] != list(range(len(words))):
        bad.append("the turns do not share out the words")
    if any(a["speaker"] == b["speaker"] for a, b in zip(turns, turns[1:])):
        bad.append("two turns in a row are one speaker's")
    if any(w["speaker"] != t["speaker"] for t in turns for w in words[t["first"]:t["last"] + 1]):
        bad.append("a word is not its turn's speaker's")
    if any(not (-0.01 <= x["start"] <= x["end"] <= dur + 0.01) for x in words + ann["events"]):
        bad.append("a time lies outside the row")
    if any(a["start"] > b["start"] + 0.5 for a, b in zip(words, words[1:])):
        bad.append("the words are out of order")
    if not cfg["conv_min_s"] <= dur <= cfg["conv_max_s"] + 0.01 or abs(r["end"] - r["start"] - dur) > 0.002:
        bad.append("the duration is outside the settings")
    n = Counter(e["kind"] == "pause" for e in ann["events"])
    if (r["n_turns"], r["n_speakers"], r["n_pauses"], r["n_overlaps"], r["n_fillers"]) != (
            len(turns), len(ann["speakers"]), n[True], len(ann["overlap"]), sum(w["filler"] for w in words)):
        bad.append("a count is not the annotation's")
    if r["n_segments"] != len(r["segments"]) or sorted({s for t in turns for s in t["ids"] if not is_piece(s)}) != \
            sorted(r["segments"]):
        bad.append("the segments named are not the turns'")
    said = [w["text"] for w in words]
    at = 0
    for s in r["segments"]:
        mine = seg_words.get(s)
        if mine is None or not s.startswith(r["recording"] + "_"):
            bad.append("a segment named is not a row of the release")
            break
        try:
            at = next(i for i in range(at, len(said) - len(mine) + 1) if said[i:i + len(mine)] == mine) + len(mine)
        except StopIteration:
            bad.append("a segment's words are not in the conversation")
            break
    return bad


def explain(r):
    """What makes a row fail the time and order checks: the words and events outside it, the words that go back, each
    with the turn (and so the segment rows and pieces) it is in. Times are the row's."""
    ann, dur = json.loads(r["annotation"]), r["duration"]
    words, out = ann["words"], [f"--- {r['id']} {dur:.2f} s"]
    turn_of = {i: t for t in ann["turns"] for i in range(t["first"], t["last"] + 1)}
    where = lambda i: f"turn {ann['turns'].index(turn_of[i])} {turn_of[i]['ids']}"      # noqa: E731
    for i, w in enumerate(words):
        if not -0.01 <= w["start"] <= w["end"] <= dur + 0.01:
            out.append(f"  word {i} [{w['start']:.3f}, {w['end']:.3f}] outside, {where(i)}")
    for e in ann["events"]:
        if not -0.01 <= e["start"] <= e["end"] <= dur + 0.01:
            out.append(f"  {e['kind']} [{e['start']:.3f}, {e['end']:.3f}] outside, source {e['source']}, turn {e.get('turn')}")
    for i, (a, b) in enumerate(zip(words, words[1:])):
        if a["start"] > b["start"] + 0.5:
            out.append(f"  word {i} at {a['start']:.3f} ({where(i)}) before word {i + 1} at {b['start']:.3f} ({where(i + 1)})")
    return "\n".join(out)


def main():
    import pyarrow.parquet as pq
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--audio", type=int, default=200, help="rows whose audio is decoded")
    ap.add_argument("--explain", type=int, default=0, help="print what fails in this many rows of each check on times")
    args = ap.parse_args()
    cfg = json.loads((args.hf / "export_config.json").read_text())
    seg_words = {}
    for f in sorted((args.hf / "data").glob("*.parquet")):
        for r in pq.read_table(f, columns=["id", "annotation"]).to_pylist():
            seg_words[r["id"]] = [w["text"] for w in json.loads(r["annotation"])["words"]]
    files = sorted((args.hf / "conversations").glob("*.parquet"))
    schemas = {str(pq.read_schema(f).remove_metadata()) for f in files}
    assert len(schemas) == 1, f"{len(schemas)} different schemas across {len(files)} shards"
    cols = [c for c in pq.read_schema(files[0]).names if c != "audio"]
    rows = [r for f in files for r in pq.read_table(f, columns=cols).to_pylist()]
    found, ids, used = defaultdict(list), Counter(r["id"] for r in rows), Counter()
    for r in rows:
        for why in faults(r, seg_words, cfg):
            found[why].append(r["id"])
        used.update(r["segments"])
    if any(n > 1 for n in ids.values()):
        found["an id is used twice"] = [i for i, n in ids.items() if n > 1]
    if any(n > 1 for n in used.values()):
        found["a segment is in two conversations"] = [i for i, n in used.items() if n > 1]
    by = {r["id"]: r for r in rows}
    if any((r["next"] and by.get(r["next"], {}).get("prev") != r["id"]) for r in rows):
        found["next and prev do not agree"] = [r["id"] for r in rows if r["next"] and by.get(r["next"], {}).get("prev") != r["id"]]
    heard = 0
    for f in files:
        if heard >= args.audio:
            break
        pf = pq.ParquetFile(f)
        for r in pf.read_row_group(0, columns=["id", "duration", "audio"]).to_pylist()[: max(1, args.audio // len(files))]:
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            heard += 1
            if sr != 24000 or abs(len(x) / sr - r["duration"]) > 0.01:
                found["the audio is not the row's length"].append(r["id"])
    print(f"{len(rows)} conversation rows in {len(files)} shards over {len(seg_words)} segment rows; "
          f"{len(used)} segments are in a conversation; {heard} rows' audio decoded")
    for why, bad in found.items():
        print(f"  {why}: {len(bad)} rows, e.g. {bad[:3]}")
        if args.explain and why in ("a time lies outside the row", "the words are out of order"):
            for i in bad[: args.explain]:
                print(explain(by[i]))
    print("CONVERSATIONS_OK" if rows and not found else "CONVERSATIONS_NOT_OK")
    return 0 if rows and not found else 1


if __name__ == "__main__":
    sys.exit(main())
