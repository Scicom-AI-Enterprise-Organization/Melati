"""Joined rows: one speaker's consecutive segment rows joined across the silent pauses between them.

Segment rows end at every diarizer turn, and the diarizer splits one speaker's speech into many turns: on 221 uncut
YODAS2 videos the median segment row is 3.4 s and 44% are under 3 s. A joined row holds a run of rows that
  - belong to the same speaker and ship the same audio version (the mix or the music-free vocal),
  - are neighbours in segments.jsonl (no segment between them was left out of the release),
  - are at most join_max_gap_s apart, with no speech in the pause that neither row holds (vad.json), and
  - span at most join_max_s together.
Nothing is transcribed again: each row's annotation is shifted to the joined row's time and the word indices of its
spans moved along, and the text is rendered from that (melati.tags.render). A silence of join_pause_tag_s or more
between the last word of one row and the first of the next is a [pause] event. A row no neighbour joins is a joined
row on its own, so the joined rows cover every released row once. The audio is cut from the recording over the
whole span (melati.pipeline.joined_rows), pause included: neither row's clip holds it.
"""
from __future__ import annotations

import json
from collections import Counter

from melati.tags import Annotation, Event, Span, render

PAUSE = "pause"


def _speech_between(islands, own, a: float, b: float, floor: float = 0.05) -> bool:
    """Is there speech in (a, b) that is not one of `own` islands?"""
    for s, e in islands:
        lo, hi = max(s, a), min(e, b)
        if hi - lo <= floor:
            continue
        covered = sum(max(0.0, min(hi, oe) - max(lo, os_)) for os_, oe in own)
        if hi - lo - covered > floor:
            return True
    return False


def groups(rows, segs, islands, cfg) -> list[list[int]]:
    """Indices of `rows` (one recording's released segment rows, in order) joined into each joined row.
    `segs`: the recording's segments.jsonl rows; `islands`: its vad.json speech islands (None: unknown, so no row
    joins another)."""
    if islands is None:
        return [[i] for i in range(len(rows))]
    gap_max, len_max = cfg.get("join_max_gap_s", 1.0), cfg.get("join_max_s", 20.0)
    pos = {s["seg"]: i for i, s in enumerate(segs)}
    own = {s["seg"]: s.get("islands") or [] for s in segs}
    out = []
    for i, r in enumerate(rows):
        if out:
            g = out[-1]
            p, first = rows[g[-1]], rows[g[0]]
            if (r["speaker"] == p["speaker"] and r.get("audio_version") == p.get("audio_version")
                    and pos.get(r["id"], -9) == pos.get(p["id"], -9) + 1
                    and 0.0 <= r["start"] - p["end"] <= gap_max and r["end"] - first["start"] <= len_max
                    and not _speech_between(islands, own[p["id"]] + own[r["id"]], p["end"], r["start"])):
                g.append(i)
                continue
        out.append([i])
    return out


def build(rec_id: str, k: int, held, cfg):
    """`held`: the segment rows of one group, in order -> (row, (start, end) in recording time, audio version)."""
    t0, t1 = held[0]["start"], held[-1]["end"]
    ann = Annotation()
    for r in held:
        a = Annotation.from_json(json.loads(r["annotation"]))
        dt, base = r["start"] - t0, len(ann.words)
        if ann.words and a.words:
            w0, w1 = ann.words[-1], a.words[0]
            gap = (w1.start + dt) - w0.end
            busy = any(e.start < w1.start + dt and e.end > w0.end for e in ann.events) \
                or any(e.start + dt < w1.start + dt and e.end + dt > w0.end for e in a.events)
            if cfg.get("join_pause_tag_s") and gap >= cfg["join_pause_tag_s"] and not busy:
                ann.events.append(Event(PAUSE, round(w0.end, 3), round(w1.start + dt, 3), round(gap, 3), "join"))
        for w in a.words:
            w.start, w.end = round(w.start + dt, 3), round(w.end + dt, 3)
        for e in a.events:
            e.start, e.end = round(e.start + dt, 3), round(e.end + dt, 3)
        ann.words += a.words
        ann.events += a.events
        ann.emotion += [Span(s.label, s.first + base, s.last + base, s.conf, s.source) for s in a.emotion]
        ann.delivery += [Span(s.label, s.first + base, s.last + base, s.conf, s.source) for s in a.delivery]
    ann.events.sort(key=lambda e: (e.start, e.end))
    # one label's spans that meet across a join become one (<happy> to the end of one row and from the start of the
    # next is one stretch of happy speech)
    for name in ("emotion", "delivery"):
        spans = []
        for s in sorted(getattr(ann, name), key=lambda s: (s.first, s.last)):
            if spans and spans[-1].label == s.label and spans[-1].last + 1 == s.first:
                spans[-1] = Span(s.label, spans[-1].first, s.last, min(spans[-1].conf, s.conf), spans[-1].source)
            else:
                spans.append(s)
        setattr(ann, name, spans)
    gaps = [b["start"] - a["end"] for a, b in zip(held, held[1:])]
    lang = Counter()
    for r in held:
        lang[r.get("language")] += r["duration"]
    w8 = lambda key: [(r[key], r["duration"]) for r in held if r.get(key) is not None]  # noqa: E731
    mean = lambda xs: round(sum(v * d for v, d in xs) / sum(d for _, d in xs), 4) if xs else None  # noqa: E731
    snd = {}
    for r in held:
        for x in r.get("sounds") or []:
            snd[x["label"]] = max(snd.get(x["label"], 0.0), x["p"])
    aligns = [r["align_score"] for r in held if r.get("align_score") is not None]
    row = {
        "id": f"{rec_id}_j{k:04d}", "recording": rec_id, "speaker": held[0]["speaker"],
        "start": round(t0, 3), "end": round(t1, 3), "duration": round(t1 - t0, 3),
        "language": max(lang, key=lambda x: (lang[x], str(x))),
        "text": render(ann, emotions=False, delivery=False, events=False),
        "tagged_text": render(ann), "tagged_text_hesitates": render(ann, fillers_as="tag"),
        "annotation": json.dumps(ann.to_json(), ensure_ascii=False),
        "segments": [r["id"] for r in held], "n_segments": len(held),
        "pause_s": round(sum(gaps), 3), "longest_pause_s": round(max(gaps + [0.0]), 3),
        "n_events": sum(e.source not in ("sounds", "join") for e in ann.events),
        "n_pauses": sum(e.source == "join" for e in ann.events),
        "n_sound_tags": sum(e.source == "sounds" for e in ann.events), "n_fillers": sum(w.filler for w in ann.words),
        "audio_version": held[0].get("audio_version"),
        "mos": mean(w8("mos")), "mos_min": min((v for v, _ in w8("mos")), default=None),
        "dnsmos": mean(w8("dnsmos")),
        "align_score_min": round(min(aligns), 4) if aligns else None,
        "edge_clip_start": held[0].get("edge_clip_start"), "edge_clip_end": held[-1].get("edge_clip_end"),
        "sounds": ([{"label": a, "p": p} for a, p in sorted(snd.items(), key=lambda kv: -kv[1])]
                   if any(r.get("sounds") is not None for r in held) else None),
    }
    return row, (t0, t1), row["audio_version"]


def rows(rec_id: str, seg_rows, segs, islands, cfg):
    """A recording's joined rows as (row, (start, end), audio version), `prev` and `next` naming each other."""
    out = [build(rec_id, k, [seg_rows[i] for i in g], cfg) for k, g in enumerate(groups(seg_rows, segs, islands, cfg))]
    for i, (row, _, _) in enumerate(out):
        row["prev"] = out[i - 1][0]["id"] if i else None
        row["next"] = out[i + 1][0]["id"] if i + 1 < len(out) else None
    return out
