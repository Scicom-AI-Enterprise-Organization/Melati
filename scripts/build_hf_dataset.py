#!/usr/bin/env python3
"""Pack Melati's output into the Hugging Face dataset, block by block as the run finishes recordings: parquet shards
of one row per segment with its 24 kHz FLAC inline, every manifest column, and the features metadata that makes
`datasets` decode `audio`. RUNS ON THE BOX.

    python scripts/build_hf_dataset.py --sources $MELATI_DATA/podcast/sources.jsonl \\
        --work $MELATI_DATA/podcast/work --out $MELATI_DATA/podcast/hf --workers 16 [--final]

The source list is cut into fixed blocks of --block recordings, in its own order, and a block becomes one shard,
<out>/data/train-BBBBB.parquet, once every recording in it has finished every stage (with --final, once the run is
over: a recording that failed for good is left out and listed in stats.json). A shard is written once, so a re-run
packs only the blocks finished since, and an upload sends only those. The rows are melati.pipeline.export_rows, what
the export stage writes as files, here encoded in memory. <out>/stats.json (scripts/dataset_card.py turns it into the
card and its figures) is recomputed over every shard on each run; <out>/export_config.json holds the thresholds every
tag was decided at.

Where the conv stage has run, the same block also becomes <out>/conversations/train-BBBBB.parquet: one row per
stretch of conversation, every speaker in it, with its own audio (melati.pipeline.conversation_rows), the dataset's
second configuration. The same block's joined rows (melati.join: one speaker's neighbouring segment rows across the
silent pauses between them, melati.pipeline.joined_rows) become <out>/joined/train-BBBBB.parquet, the third;
--joined-only adds them to blocks packed before they existed.
"""
import argparse
import io
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SR = 24000
SOURCE = "malaysia-ai/malaysian-podcast-youtube"
EMPTY = 1024        # bytes: the source holds 50 four-byte placeholder files with no audio; no block waits for them
YT = re.compile(r"\s*\[([A-Za-z0-9_-]{11})\]$")
WINDOWED = re.compile(r"_w\d+S\d+$")   # a speaker id of a recording diarized in ten-minute windows (melati/diarize.py)
DROP = ("audio", "asr_no_speech_prob", "source_stem")       # rebuilt below, never filled, or split in two
DIGIT, ACRONYM = re.compile(r"\d"), re.compile(r"\b[A-Z]{2,}\b")     # text a TTS front end has to spell out


def features():
    from datasets import Audio, Features, Value
    f = {"audio": Audio(sampling_rate=SR)}
    s, d, i, b = Value("string"), Value("float64"), Value("int64"), Value("bool")
    for k, t in [("id", s), ("recording", s), ("speaker", s), ("start", d), ("end", d), ("duration", d),
                 ("language", s), ("text", s), ("asr_text", s), ("tagged_text", s), ("tagged_text_hesitates", s),
                 ("annotation", s), ("emotion_segment", s), ("emotion_segment_p", d),
                 ("sounds", [{"label": s, "p": d}]), ("n_sound_tags", i), ("n_events", i),
                 ("n_breaths", i), ("n_laughs", i), ("n_coughs", i), ("n_sniffs", i), ("n_throat_clears", i),
                 ("whispered", b), ("n_fillers", i), ("n_dropped_words", i), ("squeezed_words", i),
                 ("audio_version", s), ("background_db", d), ("mos", d), ("mos_vocal", d), ("mos_mix", d),
                 ("dnsmos", d), ("lufs", d), ("peak_db", d), ("align_score", d), ("edge_clip_start", b),
                 ("edge_clip_end", b), ("forced_cut", b), ("overlap_s_removed", d), ("asr_avg_logprob", d),
                 ("asr_fallback_t", d), ("asr_looped", b), ("prev", s), ("next", s), ("source", s),
                 ("source_title", s), ("youtube_id", s)]:
        f[k] = t
    return Features(f)


def conv_features():
    from datasets import Audio, Features, Value
    f = {"audio": Audio(sampling_rate=SR)}
    s, d, i = Value("string"), Value("float64"), Value("int64")
    for k, t in [("id", s), ("recording", s), ("start", d), ("end", d), ("duration", d), ("n_speakers", i),
                 ("speakers", [s]), ("n_turns", i), ("language", s), ("languages", [s]), ("text", s),
                 ("tagged_text", s), ("annotation", s), ("segments", [s]), ("n_segments", i), ("n_added_turns", i),
                 ("n_overlaps", i), ("overlap_s", d), ("pause_s", d), ("longest_pause_s", d), ("unwritten_s", d),
                 ("n_events", i), ("n_between_events", i), ("n_pauses", i), ("n_sound_tags", i), ("n_fillers", i),
                 ("audio_version", s), ("mos", d), ("mos_min", d), ("align_score_min", d),
                 ("sounds", [{"label": s, "p": d}]), ("lufs", d), ("peak_db", d), ("prev", s), ("next", s),
                 ("source", s), ("source_title", s), ("youtube_id", s)]:
        f[k] = t
    return Features(f)


def conv_row_of(r, flac: bytes, source: str = SOURCE):
    stem = r.get("source_stem") or ""
    m = YT.search(stem)
    out = {k: v for k, v in r.items() if k not in ("audio", "source_stem")}
    out.update(audio={"bytes": flac, "path": f"{r['recording']}/{r['id']}.flac"}, source=source,
               source_title=YT.sub("", stem) if m else stem, youtube_id=m.group(1) if m else None)
    return out


def joined_features():
    from datasets import Audio, Features, Value
    f = {"audio": Audio(sampling_rate=SR)}
    s, d, i, b = Value("string"), Value("float64"), Value("int64"), Value("bool")
    for k, t in [("id", s), ("recording", s), ("speaker", s), ("start", d), ("end", d), ("duration", d),
                 ("language", s), ("text", s), ("tagged_text", s), ("tagged_text_hesitates", s), ("annotation", s),
                 ("segments", [s]), ("n_segments", i), ("pause_s", d), ("longest_pause_s", d), ("n_events", i),
                 ("n_pauses", i), ("n_sound_tags", i), ("n_fillers", i), ("audio_version", s), ("mos", d),
                 ("mos_min", d), ("dnsmos", d), ("align_score_min", d), ("edge_clip_start", b), ("edge_clip_end", b),
                 ("sounds", [{"label": s, "p": d}]), ("lufs", d), ("peak_db", d), ("prev", s), ("next", s),
                 ("source", s), ("source_title", s), ("youtube_id", s)]:
        f[k] = t
    return Features(f)


def joined_path(out: Path, b: int) -> Path:
    return out / "joined" / f"train-{b:05d}.parquet"


def joined_stats(rows, seg_rows: int):
    """The joined rows, for the card: how long they are against the segment rows they hold."""
    if not rows:
        return {"rows": 0}
    dur = np.array([r["duration"] for r in rows])
    return {"rows": len(rows), "hours": round(float(dur.sum()) / 3600, 1), "segment_rows": seg_rows,
            "joined_rows": int(sum(r["n_segments"] > 1 for r in rows)),
            "duration_s": {str(p): round(float(np.percentile(dur, p)), 3) for p in (10, 50, 90, 99)},
            "share_lt_3s": round(float((dur < 3).mean()), 4), "pauses": int(sum(r["n_pauses"] for r in rows)),
            "duration_hist": np.histogram(dur, bins=np.arange(0, 31, 1))[0].tolist()}


def conv_path(out: Path, b: int) -> Path:
    return out / "conversations" / f"train-{b:05d}.parquet"


def flac_of(x) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1.0, 1.0), SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def row_of(r, flac: bytes, source: str = SOURCE):
    ann = json.loads(r["annotation"])
    kinds = Counter(e["kind"] for e in ann.get("events") or [])
    stem = r.get("source_stem") or ""
    m = YT.search(stem)
    out = {k: v for k, v in r.items() if k not in DROP}
    out.update(audio={"bytes": flac, "path": f"{r['recording']}/{r['id']}.flac"}, n_breaths=kinds["breathes"],
               n_laughs=kinds["laughs"], n_coughs=kinds["coughs"], n_sniffs=kinds["sniffs"],
               n_throat_clears=kinds["clears throat"],
               whispered=any(d["label"] == "whisper" for d in ann.get("delivery") or []), source=source,
               source_title=YT.sub("", stem) if m else stem, youtube_id=m.group(1) if m else None)
    return out


def shard_path(out: Path, b: int) -> Path:
    return out / "data" / f"train-{b:05d}.parquet"


def left_out_path(out: Path, b: int) -> Path:
    """What a shard's block left out of the release, by reason (melati.stage_export.release_drop): kept beside the
    shards, never uploaded, read back into stats.json."""
    return out / "left_out" / f"train-{b:05d}.json"


def pack(job):
    """One block -> one shard: every finished recording's segments, FLAC-encoded in memory."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from melati.pipeline import conversation_rows, export_rows, joined_rows
    b, recs, work, out, joined_only, source, cfg = job
    rows, dropped, talks, why, conv, joined = [], {}, [], {}, False, []
    for rec in recs:
        if not (Path(work) / rec["id"] / "fill.jsonl").exists():
            continue
        mine = export_rows(Path(work), rec, cfg, audio=not joined_only, dropped=dropped)
        joined += [conv_row_of(r, flac_of(x), source) for r, x in joined_rows(Path(work), rec, cfg, seg_rows=[r for r, _ in mine])]
        if joined_only:
            continue
        rows += [row_of(r, flac_of(x), source) for r, x in mine]
        if (Path(work) / rec["id"] / "conv.json").exists():
            conv = True
            talks += [conv_row_of(r, flac_of(x), source) for r, x in
                      conversation_rows(Path(work), rec, cfg, seg_rows=[r for r, _ in mine], stats=why)]
    # written before the segments' shard, which is what marks a block done
    (Path(out) / "joined").mkdir(exist_ok=True)
    tmp = joined_path(Path(out), b).with_suffix(".part")
    pq.write_table(pa.Table.from_pylist(joined, schema=joined_features().arrow_schema), tmp, compression="zstd",
                   row_group_size=50)
    tmp.replace(joined_path(Path(out), b))
    if joined_only:
        return b, len(joined), joined_path(Path(out), b).stat().st_size
    left = left_out_path(Path(out), b)
    left.parent.mkdir(parents=True, exist_ok=True)
    left.write_text(json.dumps(dropped))
    if conv:                                    # written before the segments' shard, which is what marks a block done
        (Path(out) / "conversations").mkdir(exist_ok=True)
        left.with_name(left.stem + ".conversations.json").write_text(json.dumps(why))
        tmp = conv_path(Path(out), b).with_suffix(".part")
        pq.write_table(pa.Table.from_pylist(talks, schema=conv_features().arrow_schema), tmp, compression="zstd",
                       row_group_size=20)
        tmp.replace(conv_path(Path(out), b))
    path = shard_path(Path(out), b)
    tmp = path.with_suffix(".part")
    pq.write_table(pa.Table.from_pylist(rows, schema=features().arrow_schema), tmp, compression="zstd",
                   row_group_size=100)
    tmp.replace(path)
    return b, len(rows), path.stat().st_size


def stats(rows, src):
    """What the card says, from every packed shard's columns (not the audio)."""
    h = lambda xs: round(sum(xs) / 3600, 2)  # noqa: E731
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r["language"] or "none"].append(r["duration"])
    ev, emo, dlv, by_src, fill, laugh_over = Counter(), Counter(), Counter(), Counter(), 0, 0
    snd, snd_rows = Counter(), 0                    # AudioSet sound tags, apart from the non-verbal ones
    for r in rows:
        ann = json.loads(r["annotation"])
        for d in ann.get("delivery") or []:
            dlv[d["label"]] += 1
        kinds = [e["kind"] for e in ann.get("events") or [] if e.get("source") == "sounds"]
        snd.update(kinds)
        snd_rows += bool(kinds)
        for e in ann.get("events") or []:
            if e.get("source") == "sounds":
                continue
            ev[e["kind"]] += 1
            by_src[f"{e['kind']}/{e.get('source', '')}"] += 1
            if e["kind"] == "laughs" and e.get("overlap", 0) > 0.5:
                laugh_over += 1
        for s in ann.get("emotion") or []:
            emo[s["label"]] += 1
        fill += sum(1 for w in ann.get("words") or [] if w.get("filler"))
    dur = np.array([r["duration"] for r in rows])
    hours = float(dur.sum() / 3600)
    q = lambda key: [r[key] for r in rows if r.get(key) is not None]  # noqa: E731
    pct = lambda v, qs: {str(p): round(float(np.percentile(v, p)), 3) for p in qs} if len(v) else {}  # noqa: E731
    emilia = [r for r in rows if 3 <= r["duration"] <= 30 and (r["dnsmos"] or 0) >= 3]
    # the strictest set the columns give: both scores, no word cut at an edge, no squeezed words, a sure alignment
    strict = [r for r in emilia if (r["mos"] or 0) >= 3 and not r["edge_clip_start"] and not r["edge_clip_end"]
              and (r.get("squeezed_words") or 0) < 2 and (r["align_score"] or 0) >= 0.8]
    windowed = {r["recording"] for r in rows if WINDOWED.search(r["speaker"])}     # speaker ids per window
    # real rows for the card's example: an emotion scope and a non-verbal tag in one short, well-scored segment
    rich = [r for r in rows if r["tagged_text"].startswith("<") and "[" in r["tagged_text"]
            and len(r["tagged_text"]) <= 140 and (r["mos"] or 0) >= 3 and r["language"] == "ms"]
    rich.sort(key=lambda r: -((r["align_score"] or 0) + (r["mos"] or 0)))
    return dict(src, **{
        "recordings_with_rows": len({r["recording"] for r in rows}), "segments": len(rows),
        "hours": round(hours, 1), "speakers": len({r["speaker"] for r in rows}),
        "hours_by_language": {k: h(v) for k, v in sorted(by_lang.items(), key=lambda kv: -sum(kv[1]))},
        "segments_by_language": {k: len(v) for k, v in sorted(by_lang.items(), key=lambda kv: -len(kv[1]))},
        "duration_s": pct(dur, (1, 10, 50, 90, 99)),
        "duration_hist": np.histogram(dur, bins=np.arange(0, 31, 1))[0].tolist(),
        "events": dict(ev), "events_per_hour": {k: round(v / hours, 2) for k, v in ev.items()},
        "event_sources": dict(by_src), "delivery_spans": dict(dlv),
        "delivery_per_hour": {k: round(v / hours, 2) for k, v in dlv.items()},
        "laughs_over_speech": laugh_over,
        "emotion_spans": dict(emo), "emotion_segments": dict(Counter(r["emotion_segment"] for r in rows)),
        "fillers": fill, "fillers_per_hour": round(fill / hours, 1),
        "audio_version": dict(Counter(r["audio_version"] for r in rows)),
        "mos": pct(q("mos"), (10, 25, 50, 75, 90)), "dnsmos": pct(q("dnsmos"), (10, 25, 50, 75, 90)),
        "mos_hist": np.histogram(q("mos"), bins=np.arange(1, 5.01, 0.1))[0].tolist(),
        "dnsmos_hist": np.histogram(q("dnsmos"), bins=np.arange(1, 5.01, 0.1))[0].tolist(),
        "asr_looped": sum(bool(r["asr_looped"]) for r in rows),
        "squeezed": {"segments": sum((r.get("squeezed_words") or 0) >= 2 for r in rows),
                     "hours": h([r["duration"] for r in rows if (r.get("squeezed_words") or 0) >= 2])},
        "edge_clipped": sum(bool(r["edge_clip_start"] or r["edge_clip_end"]) for r in rows),
        "emilia_filter": {"segments": len(emilia), "hours": h([r["duration"] for r in emilia])},
        "strict_filter": {"segments": len(strict), "hours": h([r["duration"] for r in strict])},
        "text_forms": {"with_digit": sum(bool(DIGIT.search(r["text"] or "")) for r in rows),
                       "with_acronym": sum(bool(ACRONYM.search(r["text"] or "")) for r in rows)},
        "windowed": {"recordings": len(windowed), "hours": h([r["duration"] for r in rows if r["recording"] in windowed])},
        "examples": [{"id": r["id"], "tagged_text": r["tagged_text"]} for r in rich[:10]],
        "sound_tags": dict(snd.most_common()), "sound_tags_per_hour": {k: round(v / hours, 2) for k, v in snd.items()},
        "rows_with_sound_tags": snd_rows,
        "sounds": sounds_stats(rows, h),
    })


def conv_stats(talks, seg_s: dict, why: dict, files):
    """The conversation rows, for the card: how long, how many speakers, and what they hold that no segment row does."""
    from melati.conversation import is_piece
    if not talks:
        return {"rows": 0}
    dur = np.array([r["duration"] for r in talks])
    hours = float(dur.sum() / 3600)
    pct = lambda v, qs: {str(p): round(float(np.percentile(v, p)), 2) for p in qs}  # noqa: E731
    ev, tok = Counter(), Counter()
    for r in talks:
        ann = json.loads(r["annotation"])
        ev.update(e["kind"] for e in ann["events"] if e["source"].endswith("between"))
        tok.update(w["text"].strip(".,!?").lower() for t in ann["turns"] for i in t["ids"] if is_piece(i)
                   for w in ann["words"][t["first"]:t["last"] + 1] if len(t["ids"]) == 1)
    many = [r for r in talks if r["n_speakers"] >= 2]
    rich = [r for r in many if 20 <= r["duration"] <= 45 and r["n_turns"] >= 4 and "[" in r["tagged_text"]
            and r["language"] == "ms" and (r["mos"] or 0) >= 3 and len(r["tagged_text"]) <= 700]
    rich.sort(key=lambda r: -(r["n_added_turns"] + r["n_between_events"] + (r["align_score_min"] or 0)))
    return {
        "rows": len(talks), "hours": round(hours, 1), "recordings": len({r["recording"] for r in talks}),
        # how much of the segments' speech is also in a conversation row
        "segment_hours": round(sum(seg_s[i] for r in talks for i in r["segments"]) / 3600, 1),
        "share_of_segment_hours": round(sum(seg_s[i] for r in talks for i in r["segments"]) / max(sum(seg_s.values()), 1e-9), 3),
        "duration_s": pct(dur, (1, 10, 50, 90, 99)), "duration_hist": np.histogram(dur, bins=np.arange(0, 131, 10))[0].tolist(),
        "speakers": {str(k): v for k, v in sorted(Counter(r["n_speakers"] for r in talks).items())},
        "hours_by_speakers": {str(k): round(sum(r["duration"] for r in talks if r["n_speakers"] == k) / 3600, 2)
                              for k in sorted({r["n_speakers"] for r in talks})},
        "two_or_more": {"rows": len(many), "hours": round(sum(r["duration"] for r in many) / 3600, 1)},
        "turns": pct([r["n_turns"] for r in talks], (10, 50, 90)), "turns_total": sum(r["n_turns"] for r in talks),
        "segments": sum(r["n_segments"] for r in talks), "added_turns": sum(r["n_added_turns"] for r in talks),
        "overlaps": sum(r["n_overlaps"] for r in talks), "overlap_hours": round(sum(r["overlap_s"] for r in talks) / 3600, 2),
        "rows_with_overlap": sum(r["n_overlaps"] > 0 for r in talks),
        "pause_hours": round(sum(r["pause_s"] for r in talks) / 3600, 2), "pauses_tagged": sum(r["n_pauses"] for r in talks),
        "longest_pause_s": pct([r["longest_pause_s"] for r in talks], (50, 90)),
        "unwritten_hours": round(sum(r["unwritten_s"] for r in talks) / 3600, 3),
        "between_events": dict(ev), "between_events_per_hour": {k: round(v / hours, 2) for k, v in ev.items()},
        "events": sum(r["n_events"] for r in talks), "fillers": sum(r["n_fillers"] for r in talks),
        "added_turn_words": dict(tok.most_common(20)),
        "hours_by_language": {k: round(sum(r["duration"] for r in talks if r["language"] == k) / 3600, 2)
                              for k in sorted({r["language"] or "none" for r in talks})},
        "audio_version": dict(Counter(r["audio_version"] for r in talks)),
        "mos": pct([r["mos"] for r in talks if r["mos"] is not None], (10, 50, 90)),
        "not_written": dict(sorted(why.items())), "shards": len(files),
        "parquet_gib": round(sum(f.stat().st_size for f in files) / 2 ** 30, 1),
        "examples": [{"id": r["id"], "duration": r["duration"], "tagged_text": r["tagged_text"]} for r in rich[:5]],
    }


def sounds_stats(rows, h):
    """The `sounds` column: how many rows carry it, the labels heard at 0.5 or more (the thirty most common, as
    before, and every one), and the rows with music in them, by the audio version they are exported in."""
    have = [r for r in rows if r.get("sounds") is not None]
    heard = Counter(s["label"] for r in have for s in r["sounds"] if s["p"] >= 0.5)
    music = [r for r in have if any(s["label"] == "Music" and s["p"] >= 0.5 for s in r["sounds"])]
    return {"rows": len(have), "heard_at_0.5": dict(heard.most_common(30)), "labels_heard": len(heard),
            "labels_heard_in_5_rows": sum(n >= 5 for n in heard.values()), "heard": dict(heard.most_common()),
            "music_rows": len(music),
            "music_hours": h([r["duration"] for r in music]),
            "music_by_audio_version": dict(Counter(r["audio_version"] for r in music))}


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--block", type=int, default=64, help="recordings per shard (fixed: changing it re-cuts every shard)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--final", action="store_true", help="the run is over: pack every block, leaving out what failed")
    ap.add_argument("--source", default=SOURCE, help="the source's name, in every row and in stats.json")
    ap.add_argument("--min-language-share", type=float, default=None,
                    help="leave out a row whose language the ASR model heard in less of its recording's segments")
    ap.add_argument("--joined-only", action="store_true", help="only add joined rows to blocks already packed")
    ap.add_argument("--config", type=Path, default=None,
                    help="a JSON object of melati.stage_export settings over DEFAULTS (a source's own thresholds)")
    args = ap.parse_args()
    srcs = [json.loads(l) for l in args.sources.open()]
    blocks = [srcs[i:i + args.block] for i in range(0, len(srcs), args.block)]
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    done = lambda r: (args.work / r["id"] / "fill.jsonl").exists()  # noqa: E731
    # the vocal sounds' AudioSet pass (nonverbal/audioset_pass.py, which box_full_publish.sh runs first) is not one of
    # the run's stages: a block it has not reached waits, since a shard is written once and would ship without them
    tagged = lambda r: done(r) and (args.work / r["id"] / "audioset.jsonl").exists()  # noqa: E731
    empty = lambda r: r.get("bytes", EMPTY) < EMPTY  # noqa: E731
    todo = [b for b, recs in enumerate(blocks) if not shard_path(args.out, b).exists()
            and (args.final or all(tagged(r) or empty(r) for r in recs))]
    if args.joined_only:
        todo = [b for b in range(len(blocks)) if shard_path(args.out, b).exists() and not joined_path(args.out, b).exists()]
    print(f"[hf] {len(blocks)} blocks of {args.block}; {len(blocks) - len(todo)} packed or waiting, packing {len(todo)}",
          flush=True)
    cfg = {} if args.min_language_share is None else {"min_language_share": args.min_language_share}
    if args.config:
        cfg.update(json.loads(args.config.read_text()))
    total = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (b, n, size) in enumerate(ex.map(pack, [(b, blocks[b], str(args.work), str(args.out), args.joined_only, args.source, cfg)
                                             for b in todo]), 1):
            total += size
            if k % 10 == 0 or k == len(todo):
                print(f"[hf] {k}/{len(todo)} blocks packed, {total / 2 ** 30:.1f} GiB", flush=True)
    from melati.stage_export import DEFAULTS
    (args.out / "export_config.json").write_text(json.dumps(dict(DEFAULTS, **cfg), indent=1))
    packed = [b for b in range(len(blocks)) if shard_path(args.out, b).exists()]
    recs = [r for b in packed for r in blocks[b]]
    sep = lambda r: args.work / r["id"] / "sep.json"  # noqa: E731
    dur_h = lambda rs: sum(json.loads(sep(r).read_text())["duration_s"] for r in rs if sep(r).exists()) / 3600  # noqa: E731
    src = {"source": args.source, "source_recordings": len(srcs), "blocks": len(blocks), "blocks_packed": len(packed),
           "complete": len(packed) == len(blocks),
           "release_recordings": len(recs), "release_source_hours": round(dur_h(recs), 1),
           "empty_source_files": sum(empty(r) for r in srcs),
           "failed_recordings": [r["id"] for r in recs if not done(r) and not empty(r)]}
    cols = [c for c in features() if c != "audio"]
    files = [shard_path(args.out, b) for b in packed]
    rows = [r for f in files for r in pq.read_table(f, columns=cols).to_pylist()]
    left = defaultdict(lambda: [0, 0.0])
    for b in packed:
        for why, (n, sec) in (json.loads(left_out_path(args.out, b).read_text())
                              if left_out_path(args.out, b).exists() else {}).items():
            left[why][0] += n
            left[why][1] += sec
    src["left_out"] = {k: {"segments": n, "hours": round(sec / 3600, 2)} for k, (n, sec) in sorted(left.items())}
    st = dict(stats(rows, src), shards=len(files), parquet_gib=round(sum(f.stat().st_size for f in files) / 2 ** 30, 1))
    cfiles = [conv_path(args.out, b) for b in packed if conv_path(args.out, b).exists()]
    if cfiles:
        why = Counter()
        for b in packed:
            p = left_out_path(args.out, b).with_name(f"train-{b:05d}.conversations.json")
            why.update(json.loads(p.read_text()) if p.exists() else {})
        ccols = [c for c in conv_features() if c != "audio"]
        talks = [r for f in cfiles for r in pq.read_table(f, columns=ccols).to_pylist()]
        st["conversations"] = conv_stats(talks, {r["id"]: r["duration"] for r in rows}, why, cfiles)
    jfiles = [joined_path(args.out, b) for b in packed if joined_path(args.out, b).exists()]
    if jfiles:
        jcols = ["duration", "n_segments", "n_pauses"]
        st["joined"] = joined_stats([r for f in jfiles for r in pq.read_table(f, columns=jcols).to_pylist()], len(rows))
    (args.out / "stats.json").write_text(json.dumps(st, indent=1))
    print(f"[hf] {json.dumps({k: st[k] for k in ('blocks_packed', 'segments', 'hours', 'speakers', 'parquet_gib')})}")
    if cfiles:
        c = st["conversations"]
        print(f"[hf] conversations: {json.dumps({k: c.get(k) for k in ('rows', 'hours', 'duration_s', 'speakers', 'added_turns', 'overlaps', 'between_events', 'not_written')})}")
    if jfiles:
        print(f"[hf] joined: {json.dumps({k: st['joined'].get(k) for k in ('rows', 'hours', 'duration_s', 'share_lt_3s')})}")
    print("HF_BUILD_DONE")


if __name__ == "__main__":
    main()
