"""Conversation rows: a stretch of a recording as one row, every speaker in it, the pauses between them kept. CPU.

A segment row is one speaker between two pauses. It is short (a median under three seconds in the published sample),
speech two people said at once is cut out of both, and the pause before the next row is in neither. A model of
dialogue, or of a long passage by one voice, needs the audio as it ran and a transcript that says who spoke when.
This module builds that row from what the stages already wrote, in three steps.

  pieces   the speech no segment holds: a turn under a second (stage_seg.MIN_S drops it, and "yeah" is one), the
           speech inside an overlap of two turns and what the back-off beside it gave up, and speech the diarizer
           gave to nobody. The `conv` stage (melati.pipeline.conv) transcribes and aligns each one alone.
  plan     released rows and the pieces whose transcript fits their audio, in time order, are joined into a stretch
           until a pause longer than `conv_max_pause_s`, speech nobody wrote (a row the release left out, a piece
           whose transcript does not fit, speech with no speaker; not a sound the heads tagged there) or a
           diarization window's edge (speaker ids hold only inside one). A run is cut at the longest pause that keeps a stretch under `conv_max_s`.
  build    one row: the audio from the first word's cut to the last's, the words with their speaker, every event,
           emotion and delivery span of the rows it holds, the sounds found between rows (the same two non-verbal
           heads, asked about the gaps no segment covers), `[pause]` where one speaker is silent for
           `conv_pause_tag_s` or more between two of their own words, and an `overlap` span over the words said
           while two speakers' turns both ran.

The text is one line a turn, `<|speaker:N|>` (N by first appearance in the stretch, as Fish Audio's Drama 3 numbers
its speakers) and then the turn through melati.tags.render:

    <|speaker:0|>so we went there [laughs] and <overlap>it was closed</overlap>
    <|speaker:1|>yeah [pause] <surprised>on a Saturday?</surprised>

As with segment rows, the times are the truth and the string a rendering of them. Every time in the row's annotation
is in seconds from the row's start.
"""
from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter

import numpy as np

from melati import nv_frames as NF
from melati import nv_gaps as NG
from melati.nonverbal import TO_TAG
from melati.tags import OVERLAP, PAUSE, Annotation, Event, Span, Word, is_filler, overlap_fraction, render

PIECE_ID = re.compile(r"_p\d{4}(_\d+)?$")    # a piece's id (pieces(); _<n> once split by speaker); a YouTube id may hold "_p"


def is_piece(item_id: str) -> bool:
    """Is a turn's id a piece no segment holds (rather than a segment row)?"""
    return bool(PIECE_ID.search(item_id))


PIECE_MIN_S = 0.15      # Silero's shortest island; anything under it is an edge of one
PIECE_MAX_S = 10.0      # a longer stretch nobody holds is not a turn someone slipped in: it is left unwritten
PIECE_PAD_S = 0.15      # context around a piece when it is transcribed, never into other speech
GAP_MIN_S, GAP_MAX_S = 0.2, 6.0     # the gaps between two segments' audio that are searched for non-verbal sounds
GAP_CONTEXT_S = 3.0     # speech either side of a gap, so the gap rule measures its levels as it does in a segment
FRAME_CONTEXT_S = 1.0   # ...and what the frame head reads either side of it
SQUEEZED_S = 0.025      # melati.stage_export.SQUEEZED_S
WINDOW = re.compile(r"^w(\d+)S")    # a speaker of a recording diarized in windows (melati.diarize.stitch)
TOKEN = "<|speaker:{}|>"


# ----------------------------------------------------------------------------- intervals
def minus(ivs, cuts):
    """Intervals minus cut spans, both [(start, end)]."""
    cuts = sorted(cuts)
    starts = [a for a, _ in cuts]
    out = []
    for s, e in ivs:
        k = max(0, bisect_left(starts, s) - 1)
        while k < len(cuts) and cuts[k][0] < e and s < e:
            a, b = cuts[k]
            if b > s:
                if a > s:
                    out.append((s, a))
                s = max(s, b)
            k += 1
        if e > s:
            out.append((s, e))
    return out


class Spans:
    """Disjoint spans, asked how much of them lies in [a, b]."""

    def __init__(self, spans):
        self.spans = sorted((float(s), float(e)) for s, e in spans if e > s)
        self.ends = [e for _, e in self.spans]

    def inside(self, a: float, b: float) -> float:
        if b <= a:
            return 0.0
        k, total = bisect_right(self.ends, a), 0.0
        while k < len(self.spans) and self.spans[k][0] < b:
            total += min(b, self.spans[k][1]) - max(a, self.spans[k][0])
            k += 1
        return total


def owners(turns, s: float, e: float, floor: float = 0.05):
    """The speakers whose turns hold more than `floor` seconds of [s, e], the one holding most first."""
    share = Counter()
    for ts, te, spk in turns:
        if te > s and ts < e:
            share[spk] += min(e, te) - max(s, ts)
    return [spk for spk, v in sorted(share.items(), key=lambda kv: (-kv[1], kv[0])) if v > floor]


# ----------------------------------------------------------------------------- pieces
def pieces(rec_id: str, islands, segs, turns, dur: float):
    """The speech no segment holds -> [{id, s, e, speakers, kind, clip}]. `islands`: the VAD's speech, `segs`:
    segments.jsonl, `turns`: the diarizer's [(start, end, speaker)]. kind is `turn` (one speaker), `overlap` (two or
    more) or `unowned`; `clip` is what to transcribe, the piece and up to PIECE_PAD_S of the silence around it."""
    from melati.stage_seg import merge_same_speaker
    turns = merge_same_speaker([tuple(t) for t in turns])
    held = sorted((s["speech_start"], s["speech_end"]) for s in segs)
    left = [(s, e) for s, e in minus(sorted(map(tuple, islands)), held) if e - s >= PIECE_MIN_S]
    taken = sorted(held + left)
    starts, ends = [a for a, _ in taken], sorted(b for _, b in taken)
    out = []
    for k, (s, e) in enumerate(left):
        i, j = bisect_right(ends, s + 1e-6), bisect_left(starts, e - 1e-6)
        lo, hi = (ends[i - 1] if i else 0.0), (starts[j] if j < len(starts) else dur)
        who = owners(turns, s, e)
        out.append({"id": f"{rec_id}_p{k:04d}", "s": round(s, 3), "e": round(e, 3), "speakers": who,
                    "kind": "overlap" if len(who) > 1 else "turn" if who else "unowned",
                    "clip": [round(max(lo, s - PIECE_PAD_S, 0.0), 3), round(min(hi, e + PIECE_PAD_S, dur), 3)]})
    return out


def between(segs):
    """The gaps between one segment's audio and the next's that are searched for sounds: [(start, end)]."""
    segs = sorted(segs, key=lambda s: s["start"])
    return [(a["end"], b["start"]) for a, b in zip(segs, segs[1:]) if GAP_MIN_S <= b["start"] - a["end"] <= GAP_MAX_S]


def gap_candidates(x, sr: int, regions, words, spoken, dur: float):
    """melati.nv_gaps.candidates for each gap between segments -> [(clip span, [candidate in clip time])]. The gap
    rule sets its levels from the words around a gap, so each gap is read with GAP_CONTEXT_S of both sides; `words`
    are every aligned word and `spoken` every piece, [(start, end)] in recording time, sorted. Speech is never a
    candidate: a piece counts as a word."""
    said = sorted(set(words) | set(spoken))
    starts = [s for s, _ in said]
    out = []
    for a, b in regions:
        ca, cb = max(0.0, a - GAP_CONTEXT_S), min(dur, b + GAP_CONTEXT_S)
        i, j = bisect_left(starts, ca), bisect_left(starts, cb)
        w = [{"s": s - ca, "e": min(e, cb) - ca} for s, e in said[i:j]]
        clip = x[int(ca * sr):int(cb * sr)]
        keep = [c for c in (NG.candidates(clip, w) if w else [])
                if a - 0.05 <= ca + (c["s"] + c["e"]) / 2 <= b + 0.05]
        out.append(((round(ca, 3), round(cb, 3)), keep))
    return out


# ----------------------------------------------------------------------------- what is written
def piece_why(p: dict, cfg: dict, heard: dict) -> str | None:
    """Why a piece is not written into a conversation, or None to keep it. The guard is the align stage's
    (melati.pipeline.in_doubt): a transcript that does not fit its audio is not the audio's."""
    from melati.stage_export import release_drop
    if p["kind"] == "unowned" or (p["kind"] == "overlap" and not cfg["conv_overlap"]):
        return p["kind"]
    words = p.get("words") or []
    if not p.get("text") or not words:
        return "no_text"
    if (p.get("score") or 0.0) < cfg["conv_piece_align"]:
        return "align"
    if sum(w["e"] - w["s"] < SQUEEZED_S for w in words) >= 2:
        return "squeezed"
    if sum(ch.isalpha() for ch in p["text"]) / max(p["clip"][1] - p["clip"][0], 0.1) > 25.0:
        return "too_fast"
    return release_drop({"language": p.get("language"), "text": " ".join(w["w"] for w in words)}, p, heard, cfg)


def runs_of(p: dict, turns, pad: float):
    """A written piece -> its items. A piece is transcribed whole, since it is one stretch of sound, and may hold more
    than one speaker: the end of one's sentence, both at once, the start of the other's. Each word goes to the speaker
    whose turn holds its middle; where two turns do, it is overlap, kept with the speaker of the words before it (the
    piece's main speaker at its start). Consecutive words of one speaker and one kind are an item."""
    c0, c1 = p["clip"]
    words = [{"w": w["w"], "s": c0 + w["s"], "e": c0 + w["e"], "c": w.get("c", 1.0), "filler": is_filler(w["w"])}
             for w in p["words"]]
    # the aligner can end a word after the next has begun (1.24-1.97 s, then 1.25-1.46 s); a word here ends by the
    # next one's start, so the runs cut from it keep their order and every word stays inside its own run
    for w, nxt in zip(words, words[1:]):
        w["e"] = max(w["s"], min(w["e"], nxt["s"]))
    labels, last = [], p["speakers"][0]
    for w in words:
        mid = (w["s"] + w["e"]) / 2
        here = sorted({spk for ts, te, spk in turns if ts <= mid < te} & set(p["speakers"]))
        if len(here) == 1:
            last = here[0]
        elif here and last not in here:
            last = p["speakers"][0] if p["speakers"][0] in here else here[0]
        labels.append((last, len(here) > 1))
    out = []
    for w, lab in zip(words, labels):
        if out and out[-1]["label"] == lab:
            out[-1]["words"].append(w)
        else:
            out.append({"label": lab, "words": [w]})
    items = []
    for k, run in enumerate(out):
        ws = run["words"]
        lo = c0 if k == 0 else out[k - 1]["words"][-1]["e"]
        hi = c1 if k == len(out) - 1 else out[k + 1]["words"][0]["s"]
        items.append({"kind": "overlap" if run["label"][1] else "turn", "id": p["id"] if k == 0 else f"{p['id']}_{k}",
                      "speaker": run["label"][0], "s": round(max(lo, ws[0]["s"] - pad), 3),
                      "e": round(min(hi, ws[-1]["e"] + pad), 3), "words": ws, "events": [], "emotion": [],
                      "delivery": [], "row": None, "piece": p})
    return items


def items_of(rows, segs, conv, turns, cfg, heard=None):
    """What a conversation can hold, in time order, and the speech it cannot: (items, unwritten spans, {reason: n}).
    An item is a released row or part of a piece that passed piece_why, with its words and events in recording time."""
    from melati.stage_seg import merge_same_speaker
    turns = merge_same_speaker([tuple(t) for t in turns])
    pad, why_not = cfg["edge_pad_s"], Counter()
    items, unwritten = [], []
    for r in rows:
        ann, t0 = json.loads(r["annotation"]), r["start"]
        if not ann.get("words"):
            continue                                 # counted below with the segments that are not rows
        items.append({
            "kind": "row", "id": r["id"], "speaker": r["speaker"][len(r["recording"]) + 1:], "s": t0, "e": r["end"],
            "words": [{"w": w["text"], "s": t0 + w["start"], "e": t0 + w["end"], "c": w.get("conf", 1.0),
                       "filler": bool(w.get("filler"))} for w in ann["words"]],
            "events": [{"kind": e["kind"], "s": t0 + e["start"], "e": t0 + e["end"], "p": e.get("conf", 1.0),
                        "src": e.get("source", ""), "overlap": e.get("overlap", 0.0)} for e in ann.get("events") or []],
            "emotion": ann.get("emotion") or [], "delivery": ann.get("delivery") or [], "row": r})
    written = {it["id"] for it in items}
    for s in segs:
        if s["seg"] not in written:
            unwritten += [tuple(i) for i in s.get("islands") or [[s["speech_start"], s["speech_end"]]]]
            why_not["segment_left_out"] += 1
    cuts = Spans((it["s"], it["e"]) for it in items)
    for p in (conv or {}).get("pieces") or []:
        if cuts.inside(p["s"], p["e"]) >= 0.5 * (p["e"] - p["s"]):
            why_not["inside_a_row"] += 1            # the row's own transcript already reaches over it
            continue
        why = piece_why(p, cfg, heard or {})
        if why:
            unwritten.append((p["s"], p["e"]))
            why_not[why] += 1
            continue
        items += runs_of(p, turns, pad)
    items.sort(key=lambda it: (it["s"], it["e"]))
    return in_order(items, unwritten, why_not), unwritten, dict(why_not)


def in_order(items, unwritten, why_not, back: float = 0.5):
    """Items whose words never go back more than `back` seconds, as check_conversations.py holds them to. Items are
    sorted by their padded spans, and a run of a piece can sit inside a row's span while its words come before the
    row's last ones (6 of 101,562 rows in the full run, 2026-12-03). A row always stays; a piece run that would go
    back, or that a row behind it goes back past, is speech nobody wrote (`out_of_order`)."""
    kept, reach = [], []                             # reach[k]: the latest word start in kept[:k + 1]
    last = lambda it: max((w["s"] for w in it["words"]), default=float("-inf"))   # noqa: E731
    for it in items:
        if it["words"]:
            first = it["words"][0]["s"]
            while kept and it["row"] is not None and kept[-1]["row"] is None and last(kept[-1]) > first + back:
                gone = kept.pop()
                reach.pop()
                unwritten.append((gone["s"], gone["e"]))
                why_not["out_of_order"] += 1
            if it["row"] is None and reach and reach[-1] > first + back:
                unwritten.append((it["s"], it["e"]))
                why_not["out_of_order"] += 1
                continue
        kept.append(it)
        reach.append(max(reach[-1] if reach else float("-inf"), last(it)))
    return kept


def between_events(conv, cfg):
    """The non-verbal sounds of the gaps between segments, in recording time, under the thresholds a segment's own
    are decided at: the gap head's candidates (source `<labeller>-between`) and the frame head's laughs and coughs
    (`frames-between`) where the gap head has none of the kind within 0.3 s."""
    out = []
    for b in (conv or {}).get("between") or []:
        here = []
        for c in b.get("cands") or []:
            cls = NG.decide(c.get("dist") or {}, NG.thresholds_for(c, cfg["nv_thresholds"]))
            if cls in TO_TAG:
                p = max(v for k, v in c["dist"].items() if NG.TO_CLASS.get(k) == cls)
                here.append({"kind": TO_TAG[cls], "s": c["s"], "e": c["e"], "p": round(p, 4),
                             "src": f"{c.get('by', 'omni')}-between"})
        fr = b.get("frames") or {}
        for cls, t in (cfg.get("nv_frame_thresholds") or {}).items():
            if t is None or not fr.get(cls) or cls not in TO_TAG:
                continue
            fps, kind = fr.get("fps", 10), TO_TAG[cls]
            for a_, b_, peak in NF.events(np.asarray(fr[cls], np.float32), t):
                s_, e_ = fr["t0"] + a_ / fps, fr["t0"] + b_ / fps
                if any(e["kind"] == kind and e["s"] <= e_ + 0.3 and e["e"] >= s_ - 0.3 for e in here):
                    continue
                here.append({"kind": kind, "s": round(s_, 3), "e": round(e_, 3), "p": round(peak, 4),
                             "src": "frames-between"})
        out += here
    return sorted(out, key=lambda e: e["s"])


# ----------------------------------------------------------------------------- plan
def window_of(speaker: str) -> int:
    m = WINDOW.match(speaker)
    return int(m.group(1)) if m else -1


def plan(items, unwritten, cfg):
    """Items -> stretches (lists of consecutive items). A stretch never crosses a pause over `conv_max_pause_s`, more
    than `conv_max_unwritten_s` of speech nobody wrote, or the edge of a diarization window. A run longer than
    `conv_max_s` is cut at its longest pause among those that leave at least `conv_prefer_s` before them. A stretch
    under `conv_min_s`, or of one item (that is the segment row), is not a conversation row."""
    gone = Spans(unwritten)
    runs, cur = [], []
    for it in items:
        if cur:
            p = cur[-1]
            if (it["s"] - p["e"] > cfg["conv_max_pause_s"] or window_of(it["speaker"]) != window_of(p["speaker"])
                    or gone.inside(p["e"], it["s"]) > cfg["conv_max_unwritten_s"]):
                runs.append(cur)
                cur = []
        cur.append(it)
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        a = 0
        while a < len(run):
            b = a
            while b + 1 < len(run) and run[b + 1]["e"] - run[a]["s"] <= cfg["conv_max_s"]:
                b += 1
            if b + 1 < len(run):
                late = [k for k in range(a, b + 1) if run[k]["e"] - run[a]["s"] >= cfg["conv_prefer_s"]]
                if late:
                    b = max(late, key=lambda k: (run[k + 1]["s"] - run[k]["e"], k))
            out.append(run[a:b + 1])
            a = b + 1
    return [st for st in out if len(st) >= 2 and max(it["e"] for it in st) - st[0]["s"] >= cfg["conv_min_s"]]


# ----------------------------------------------------------------------------- build
def _joined(spans):
    """Spans of one label that follow each other word for word become one (two rows' <happy> in a row)."""
    out = []
    for s in sorted(spans, key=lambda s: (s["first"], s["last"])):
        if out and out[-1]["label"] == s["label"] and out[-1]["last"] + 1 == s["first"] \
                and out[-1]["turn"] == s["turn"]:
            out[-1] = dict(out[-1], last=s["last"], conf=min(out[-1]["conf"], s["conf"]))
        else:
            out.append(dict(s))
    return out


def build(rec_id: str, k: int, st, found, unwritten, turns, cfg):
    """One stretch -> (row, (start, end) in recording time, audio version). `found`: between_events of the
    recording; `turns`: the diarizer's, to say whose a sound between two rows is."""
    t0, t1 = st[0]["s"], max(it["e"] for it in st)
    rel = lambda t: round(t - t0, 3)  # noqa: E731
    order = list(dict.fromkeys(it["speaker"] for it in st))
    tok = {s: i for i, s in enumerate(order)}
    words, tr, emotion, delivery, overlap, events = [], [], [], [], [], []
    for it in st:
        if not tr or tr[-1]["speaker"] != tok[it["speaker"]]:
            tr.append({"speaker": tok[it["speaker"]], "first": len(words), "last": len(words) - 1,
                       "start": rel(it["s"]), "end": rel(it["e"]), "ids": []})
        t, base = tr[-1], len(words)
        t["ids"].append(it["id"])
        t["end"] = rel(it["e"])
        words += [{"text": w["w"], "start": rel(w["s"]), "end": rel(w["e"]), "conf": round(float(w["c"]), 4),
                   "filler": w["filler"], "speaker": t["speaker"]} for w in it["words"]]
        t["last"] = len(words) - 1
        n, at = len(it["words"]), len(tr) - 1
        for name, into in (("emotion", emotion), ("delivery", delivery)):
            into += [{"label": s["label"], "first": base + max(0, s["first"]), "last": base + min(n - 1, s["last"]),
                      "conf": s.get("conf", 1.0), "source": s.get("source", ""), "turn": at}
                     for s in it[name] if s["first"] <= min(n - 1, s["last"])]
        if it["kind"] == "overlap":
            overlap.append({"label": OVERLAP, "first": base, "last": base + n - 1,
                            "conf": round(float(it["piece"].get("score") or 0.0), 4), "source": "diar", "turn": at})
        events += [{"kind": e["kind"], "start": rel(e["s"]), "end": rel(e["e"]), "conf": e["p"], "source": e["src"],
                    "overlap": e.get("overlap", 0.0), "speaker": t["speaker"], "turn": at} for e in it["events"]]
    # the sounds found between rows: each goes to the turn of the speaker the diarizer heard there, where that is
    # the turn before or after it, and to the nearer of the two otherwise (then with no speaker of its own)
    spoken = [Word(w["text"], w["start"], w["end"]) for w in words if not w["filler"]]
    for e in found:
        if e["s"] < t0 or e["e"] > t1:
            continue
        s_, e_ = rel(e["s"]), rel(e["e"])
        if any(x["kind"] == e["kind"] and x["start"] <= e_ + 0.3 and x["end"] >= s_ - 0.3 for x in events):
            continue
        before = max((i for i, t in enumerate(tr) if t["start"] <= s_), default=0)
        after = min(before + 1, len(tr) - 1)
        who = (owners(turns, e["s"], e["e"], floor=0.5 * (e["e"] - e["s"])) or [None])[0]
        if who is not None and tok.get(who) == tr[before]["speaker"]:
            at, spk = before, tr[before]["speaker"]
        elif who is not None and tok.get(who) == tr[after]["speaker"]:
            at, spk = after, tr[after]["speaker"]
        else:
            at, spk = (before if s_ - tr[before]["end"] <= tr[after]["start"] - e_ else after), None
        ev = Event(e["kind"], s_, e_, e["p"], e["src"])
        events.append({"kind": e["kind"], "start": s_, "end": e_, "conf": e["p"], "source": e["src"],
                       "overlap": round(overlap_fraction(ev, spoken), 3), "speaker": spk, "turn": at})
    # a pause: one speaker silent between two of their own words for conv_pause_tag_s, not counting the sounds
    # tagged there, with no speech nobody wrote in it
    gone, busy, n_pause = Spans((s - t0, e - t0) for s, e in unwritten), Spans([]), 0
    if cfg.get("conv_pause_tag_s"):
        busy = Spans(_union([(e["start"], e["end"]) for e in events]))
        for at, t in enumerate(tr):
            for i in range(t["first"], t["last"]):
                a, b = words[i]["end"], words[i + 1]["start"]
                if b - a - busy.inside(a, b) >= cfg["conv_pause_tag_s"] and gone.inside(a, b) <= 0.1:
                    events.append({"kind": PAUSE, "start": a, "end": b, "conf": 1.0, "source": PAUSE,
                                   "overlap": 0.0, "speaker": t["speaker"], "turn": at})
                    n_pause += 1
    events.sort(key=lambda e: (e["start"], e["end"]))
    ann = {"speakers": order, "turns": tr, "words": words, "events": events, "emotion": _joined(emotion),
           "delivery": _joined(delivery), "overlap": overlap}
    held = [it["row"] for it in st if it["row"] is not None]
    gaps = [b["s"] - a["e"] for a, b in zip(st, st[1:])]
    w8 = [(r["mos"], r["duration"]) for r in held if r.get("mos") is not None]
    lang = Counter()
    for it in st:
        lang[(it["row"] or it["piece"]).get("language")] += it["e"] - it["s"]
    snd = {}
    for r in held:
        for x in r.get("sounds") or []:
            snd[x["label"]] = max(snd.get(x["label"], 0.0), x["p"])
    scores = [r["align_score"] for r in held if r.get("align_score") is not None] \
        + [it["piece"]["score"] for it in st if it["row"] is None]
    row = {
        "id": f"{rec_id}_c{k:04d}", "recording": rec_id, "start": round(t0, 3), "end": round(t1, 3),
        "duration": round(t1 - t0, 3), "n_speakers": len(order), "speakers": [f"{rec_id}_{s}" for s in order],
        "n_turns": len(tr), "language": max(lang, key=lambda x: (lang[x], str(x))),
        "languages": sorted(x for x in lang if x),
        "text": text_of(ann, tags=False), "tagged_text": text_of(ann),
        "annotation": json.dumps(ann, ensure_ascii=False),
        "segments": [r["id"] for r in held], "n_segments": len(held),
        "n_added_turns": sum(it["kind"] == "turn" for it in st), "n_overlaps": len(overlap),
        "overlap_s": round(sum(it["e"] - it["s"] for it in st if it["kind"] == "overlap"), 3),
        "pause_s": round(sum(g for g in gaps if g > 0), 3), "longest_pause_s": round(max(gaps + [0.0]), 3),
        "unwritten_s": round(Spans(unwritten).inside(t0, t1), 3),
        "n_events": sum(e["source"] != "sounds" and e["kind"] != PAUSE for e in events),
        "n_between_events": sum(e["source"].endswith("between") for e in events), "n_pauses": n_pause,
        "n_sound_tags": sum(e["source"] == "sounds" for e in events), "n_fillers": sum(w["filler"] for w in words),
        "audio_version": "vocal" if any(r.get("audio_version") == "vocal" for r in held) else "mix",
        "mos": round(sum(m * d for m, d in w8) / sum(d for _, d in w8), 3) if w8 else None,
        "mos_min": min((m for m, _ in w8), default=None),
        "align_score_min": round(min(scores), 4) if scores else None,
        "sounds": ([{"label": a, "p": p} for a, p in sorted(snd.items(), key=lambda kv: -kv[1])]
                   if any(r.get("sounds") is not None for r in held) else None),
    }
    return row, (t0, t1), row["audio_version"]


def _union(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def turn_annotation(ann: dict, k: int) -> Annotation:
    """One turn of a conversation row's annotation as the Annotation melati.tags.render reads."""
    t = ann["turns"][k]
    f, n = t["first"], t["last"] - t["first"] + 1
    span = lambda s: Span(s["label"], s["first"] - f, s["last"] - f, s.get("conf", 1.0), s.get("source", ""))  # noqa: E731
    mine = lambda xs: [span(s) for s in xs if s["turn"] == k]  # noqa: E731
    return Annotation(
        words=[Word(w["text"], w["start"], w["end"], w.get("conf", 1.0), w["filler"]) for w in ann["words"][f:f + n]],
        events=[Event(e["kind"], e["start"], e["end"], e.get("conf", 1.0), e.get("source", ""), e.get("overlap", 0.0))
                for e in ann["events"] if e["turn"] == k],
        emotion=mine(ann["emotion"]), delivery=mine(ann["delivery"]) + mine(ann["overlap"]))


def text_of(ann: dict, tags: bool = True, fillers_as: str = "words") -> str:
    """A conversation row's text: a line a turn, the speaker's token and then the turn as a segment row writes it.
    tags=False leaves the words alone."""
    return "\n".join(TOKEN.format(t["speaker"]) + render(turn_annotation(ann, k), emotions=tags, delivery=tags,
                                                         events=tags, fillers_as=fillers_as)
                     for k, t in enumerate(ann["turns"]))


def rows(rec_id: str, seg_rows, segs, conv, turns, cfg, heard=None, stats: dict | None = None):
    """A recording's conversation rows -> [(row, (start, end) in recording time, audio version)]. `seg_rows`: its
    released segment rows (melati.pipeline.export_rows), `segs`: segments.jsonl, `conv`: the conv stage's conv.json,
    `turns`: the diarizer's. `stats` collects why pieces and segments stayed out."""
    items, unwritten, why_not = items_of(seg_rows, segs, conv, turns, cfg, heard)
    found = between_events(conv, cfg)
    # a laugh between two segments is voiced, so it is a piece, and it has no words: the tag is what writes it
    unwritten = minus(unwritten, [(e["s"], e["e"]) for e in found])
    out = [build(rec_id, k, st, found, unwritten, turns, cfg) for k, st in enumerate(plan(items, unwritten, cfg))]
    for i, (row, _, _) in enumerate(out):
        row["prev"] = out[i - 1][0]["id"] if i else None
        row["next"] = out[i + 1][0]["id"] if i + 1 < len(out) else None
    if stats is not None:
        for key, n in why_not.items():
            stats[key] = stats.get(key, 0) + n
        stats["items"] = stats.get("items", 0) + len(items)
        stats["items_in_rows"] = stats.get("items_in_rows", 0) + sum(
            r["n_segments"] + r["n_added_turns"] + r["n_overlaps"] for r, _, _ in out)
    return out
