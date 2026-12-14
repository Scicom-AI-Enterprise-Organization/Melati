#!/usr/bin/env python3
"""A row's tagged text with Whisper's timestamp tokens, so a recogniser trained on it gives every tag a time. CPU.

    python -m roundtrip.timed --rt $MELATI_DATA/yv3/rt --hf $MELATI_DATA/malay_c/data --hf $MELATI_DATA/yodas_c/data

Whisper writes time as segments, each between two timestamp tokens of 0.02 s:

    <|0.00|>[laughs]<|0.20|><|0.24|><happy>Okay, leg, minggu ni.</happy><|1.42|>

A row becomes segments of two kinds. A point tag is a segment of its own, between the end of the word before it and
the start of the word after it, or the event's own times where the row's annotation holds an event of that kind
there. The words between two point tags are a segment from the first word's start to the last word's end, cut
again after a sentence's last word or a pause of 0.6 s. A scope's opening tag goes with the segment of its first
word and its closing tag with the segment of its last, so the scope is read off the text as before. Times never go
back: a segment starts no earlier than the one before it ended.

Word times are the release's (`annotation.words`, the forced aligner's), matched to the text's own word tokens by
letter (on_tokens). A row gets no timed text when the two do not spell the same letters (a re-labelled row whose cut
changed), when it is longer than 30 s, or when it has no words. Adds the column `timed_text` (null for those rows) to <rt>/meta.parquet and
writes <rt>/timed.json with the counts.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from roundtrip.retext import norm, tokens

STEP = 0.02
MAX_T = 30.0
PAUSE = 0.6
SENTENCE_END = re.compile(r"[.?!。？！…]+[\"'”’)]*$")
TS = re.compile(r"<\|(\d+\.\d\d)\|>")


def stamp(t: float) -> str:
    return f"<|{min(MAX_T, max(0.0, round(t / STEP) * STEP)):.2f}|>"


def on_tokens(tw: list, words: list):
    """The aligner's words as one {"text", "start", "end"} for each of the text's own word tokens, or None when the
    two do not spell the same letters. The text of a language written without spaces is one token over many aligned
    words, so times are matched by letter: a token starts with the word holding its first letter and ends with the
    word holding its last."""
    letters = [norm(w["text"]) for w in words]
    mine = [norm(t) for t in tw]
    if "".join(letters) != "".join(mine) or not any(mine):
        return None
    owner = [k for k, x in enumerate(letters) for _ in x]          # the word each letter belongs to
    out, pos, last = [], 0, None
    for t, m in zip(tw, mine):
        if m:
            a, b = words[owner[pos]], words[owner[pos + len(m) - 1]]
            pos += len(m)
            last = b["end"]
            out.append({"text": t, "start": a["start"], "end": max(a["start"], b["end"])})
        else:                                                      # punctuation alone: no time of its own
            at = last if last is not None else (words[0]["start"] if words else 0.0)
            out.append({"text": t, "start": at, "end": at})
    return out


def timed_text(tagged_text: str, words: list, events: list, duration: float):
    """words: [{"text", "start", "end"}], events: [{"kind", "start", "end"}] -> the timed text, or None."""
    toks = tokens(tagged_text)
    tw = [v for t, v in toks if t == "w"]
    if not tw or duration > MAX_T + 0.1:
        return None
    words = on_tokens(tw, words)
    if words is None:
        return None
    left = [dict(e) for e in events or []]
    segs, cur, wi, pending = [], None, 0, []        # a segment: [start, end, [text pieces]]

    def close():
        nonlocal cur
        if cur is not None:
            segs.append(cur)
            cur = None

    for k, (t, v) in enumerate(toks):
        if t == "w":
            w = words[wi]
            if cur is None:
                cur = [w["start"], w["end"], pending + [v]]
            else:
                cur[1] = max(cur[1], w["end"])
                cur[2] += pending + [v]
            pending = []
            wi += 1
            nxt = words[wi]["start"] if wi < len(words) else None
            # a closing tag right after this word stays with it
            closes_next = k + 1 < len(toks) and toks[k + 1][0] == "c"
            if not closes_next and (SENTENCE_END.search(v) or (nxt is not None and nxt - w["end"] >= PAUSE)):
                close()
        elif t == "c":
            if cur is not None:
                cur[2][-1] += f"</{v}>"
                prev_w = words[wi - 1]
                nxt = words[wi]["start"] if wi < len(words) else None
                more = k + 1 < len(toks) and toks[k + 1][0] == "c"
                if not more and (SENTENCE_END.search(prev_w["text"]) or (nxt is not None and nxt - prev_w["end"] >= PAUSE)):
                    close()
            elif segs:
                segs[-1][2][-1] += f"</{v}>"
        elif t == "o":
            pending.append(f"<{v}>")
        else:
            close()
            a = words[wi - 1]["end"] if wi else 0.0
            b = words[wi]["start"] if wi < len(words) else duration
            b = max(a, b)
            ev = next((e for e in left if e["kind"] == v and e["end"] >= a - 0.3 and e["start"] <= b + 0.3), None)
            if ev is not None:
                left.remove(ev)
                a2 = min(max(ev["start"], a), b)
                a, b = a2, min(max(ev["end"], a2), b)
            segs.append([a, b, pending + [f"[{v}]"]])
            pending = []
    close()
    if pending and segs:                             # an opening tag with no word after it: not a row to time
        return None
    out, last = [], 0.0
    for a, b, parts in segs:
        a = max(a, last)
        b = max(b, a)
        last = b
        text = " ".join(parts)
        text = re.sub(r"(<[a-z]+>) ", r"\1", text)
        out.append(f"{stamp(a)}{text}{stamp(b)}")
    return "".join(out)


def untimed(timed: str) -> str:
    """The timed text with its timestamp tokens removed (segments joined by a space)."""
    return re.sub(r"\s+", " ", TS.sub(" ", timed)).strip()


def chunks(timed: str) -> list:
    """[(start, end, text)] of a timed text, as a decoder's answer is read."""
    out = []
    for m in re.finditer(r"<\|(\d+\.\d\d)\|>(.*?)<\|(\d+\.\d\d)\|>", timed, flags=re.S):
        out.append((float(m.group(1)), float(m.group(3)), m.group(2).strip()))
    return out


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--hf", type=Path, action="append", required=True, help="a folder of release shards; repeat")
    a = ap.parse_args()
    meta = pq.read_table(a.rt / "meta.parquet")
    rows = meta.to_pylist()
    want = {r["id"] for r in rows}
    ann = {}
    for d in a.hf:
        for f in sorted(d.glob("*.parquet")):
            t = pq.read_table(f, columns=["id", "annotation", "duration"]).to_pylist()
            for r in t:
                if r["id"] in want and r["id"] not in ann:
                    ann[r["id"]] = (r["annotation"], r["duration"])
        print(d, len(ann), flush=True)
    n = Counter()
    for r in rows:
        r["timed_text"] = None
        if r["id"] not in ann:
            n["no_annotation"] += 1
            continue
        x, dur = ann[r["id"]]
        x = json.loads(x)
        tt = timed_text(r["tagged_text"], x.get("words") or [], x.get("events") or [], dur)
        if tt is None:
            n["not_timed"] += 1
            continue
        assert tokens(untimed(tt)) == tokens(r["tagged_text"]), (r["tagged_text"], tt)
        r["timed_text"] = tt
        n["timed"] += 1
        n["segments"] += len(chunks(tt))
    pq.write_table(pa.Table.from_pylist(rows), a.rt / "meta.parquet")
    rep = {"rows": len(rows), **n, "by_set": {}}
    for r in rows:
        b = rep["by_set"].setdefault(r.get("set", "?"), {"rows": 0, "timed": 0})
        b["rows"] += 1; b["timed"] += r["timed_text"] is not None
    (a.rt / "timed.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
