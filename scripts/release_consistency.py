#!/usr/bin/env python3
"""Does every published row agree with itself, and the card with the rows? Over every shard's columns (not the audio):
the tagged text, its `[hesitates]` version and the plain text rendered again from the row's `annotation` by today's
code and compared with what was published; every word, event and span inside its segment and in order; every tag at
or above the threshold export_config.json states for it; the count columns against the annotation; the neighbours a
row names; and stats.json (what the card prints) recomputed from the rows, with the card's headline numbers looked up
in its text. scripts/release_audit.py asks whether a row can be right; this asks whether the release is the rendering
of its own annotation that the card says it is. RUNS ON THE BOX.

    python scripts/release_consistency.py --hf $MELATI_DATA/podcast/hf \\
        --out $MELATI_DATA/results/dataset/release_consistency.json

--hf holds the dataset repo as downloaded: data/train-*.parquet, export_config.json, stats.json and README.md.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_hf_dataset import stats  # noqa: E402

from melati.emotion import LABELS  # noqa: E402
from melati.stage_export import SOUNDS_INLINE, SQUEEZED_S  # noqa: E402
from melati.tags import EMOTIONS, NONVERBAL, Annotation, is_filler, render, well_formed  # noqa: E402

TOL = 0.011                                   # times are rounded to a millisecond; a word may touch the cut
KIND_OF = {"breathes": "n_breaths", "laughs": "n_laughs", "coughs": "n_coughs", "sniffs": "n_sniffs",
           "clears throat": "n_throat_clears"}
CLASS_OF = {"laughs": "laugh", "coughs": "cough", "sniffs": "sniff", "clears throat": "throat_clear",
            "breathes": "breath"}
# the AudioSet label the `sounds` column (another model than any tag source) would hear each non-verbal tag as
HEARD_AS = {"laughs": ("Laughter", "Giggle", "Chuckle, chortle", "Snicker", "Belly laugh"), "coughs": ("Cough",),
            "sniffs": ("Sniff",), "clears throat": ("Throat clearing",), "breathes": ("Breathing", "Gasp", "Sigh")}


def threshold_of(ev, cfg, tag_class):
    """The threshold an event had to pass, from the published export_config.json; None where none is stated."""
    src, cls = ev.source, CLASS_OF.get(ev.kind)
    if src == "heads-gap":
        return (cfg.get("nv_thresholds") or {}).get("heads", {}).get(cls)
    if src == "heads-frames":
        return (cfg.get("nv_frame_thresholds") or {}).get(cls)
    if src == "audioset":
        return (cfg.get("audioset_thresholds") or {}).get(cls)
    if src == "sounds":
        return (cfg.get("sounds_inline") or {}).get(tag_class.get(ev.kind))
    return None


def check_row(r, cfg, tag_class, bad, eg):
    """Every way one row can disagree with itself, counted into `bad` with a few ids each in `eg`."""
    def fail(what, detail=None):
        bad[what] += 1
        if len(eg[what]) < 5:
            eg[what].append([r["id"], detail] if detail is not None else r["id"])

    try:
        raw = json.loads(r["annotation"])
        ann = Annotation.from_json(raw)
    except Exception as e:                                        # noqa: BLE001 - any failure is the finding
        fail("annotation_not_loadable", repr(e)[:120])
        return None
    words, n, dur = ann.words, len(ann.words), r["duration"]
    if render(ann) != r["tagged_text"]:
        fail("tagged_text_is_not_the_rendering")
    if render(ann, fillers_as="tag") != r["tagged_text_hesitates"]:
        fail("tagged_text_hesitates_is_not_the_rendering")
    if render(ann, emotions=False, delivery=False, events=False) != r["text"]:
        fail("text_is_not_the_words")
    if not well_formed(r["tagged_text"] or ""):
        fail("tagged_text_not_well_formed")
    if abs(r["end"] - r["start"] - dur) > 0.002:
        fail("end_minus_start_is_not_duration", round(r["end"] - r["start"] - dur, 3))
    if not r["id"].startswith(r["recording"]) or not r["speaker"].startswith(r["recording"]):
        fail("id_or_speaker_not_of_recording")

    for i, w in enumerate(words):
        if not w.text.strip():
            fail("empty_word")
        elif len(w.text.split()) != 1:
            fail("word_of_several_tokens", w.text)
        if w.start < -TOL or w.end > dur + TOL or w.end < w.start:
            fail("word_outside_segment", [w.text, w.start, w.end, dur])
        if i and w.start < words[i - 1].start - 1e-6:
            fail("words_out_of_order")
        if i and w.start < words[i - 1].end - 0.02:
            bad["words_overlapping_20ms"] += 1                  # reported, not wrong: two forced-aligned words can touch
        if w.filler != is_filler(w.text):
            fail("filler_flag", w.text)
    kinds, sounds_n = Counter(), 0
    for e in ann.events:
        if e.source == "sounds":
            sounds_n += 1
            if e.kind not in tag_class:
                fail("sound_tag_not_in_vocabulary", e.kind)
        else:
            kinds[e.kind] += 1
            if e.kind not in NONVERBAL:
                fail("event_kind_unknown", e.kind)
        if e.start < -TOL or e.start > dur + TOL or e.end < e.start or e.end > dur + 0.5:
            fail("event_outside_segment", [e.kind, e.start, e.end, dur])
        t = threshold_of(e, cfg, tag_class)
        if t is None:
            fail("event_without_stated_threshold", f"{e.kind}/{e.source}")
        elif e.conf < t - 1e-4:
            fail("event_below_its_threshold", [f"{e.kind}/{e.source}", e.conf, t])
    for s in ann.emotion:
        if not (0 <= s.first <= s.last < n):
            fail("emotion_span_outside_words", [s.label, s.first, s.last, n])
        t = (cfg.get("emotion_thresholds") or {}).get(s.label)
        if s.label not in EMOTIONS or t is None:
            fail("emotion_without_stated_threshold", s.label)
        elif s.conf < t - 1e-4:
            fail("emotion_below_its_threshold", [s.label, s.conf, t])
    for s in ann.delivery:
        t = (cfg.get("audioset_delivery") or {}).get(s.label)
        if not (0 <= s.first <= s.last < n) or t is None or s.conf < t - 1e-4:
            fail("delivery_span_wrong", [s.label, s.first, s.last, s.conf])

    for kind, col in KIND_OF.items():
        if r[col] != kinds[kind]:
            fail(f"{col}_is_not_the_annotation", [r[col], kinds[kind]])
    if r["n_events"] != sum(kinds.values()):
        fail("n_events_is_not_the_annotation")
    if r["n_sound_tags"] != sounds_n:
        fail("n_sound_tags_is_not_the_annotation")
    if r["n_fillers"] != sum(w.filler for w in words):
        fail("n_fillers_is_not_the_annotation")
    if r["squeezed_words"] != sum(w.end - w.start < SQUEEZED_S for w in words):
        fail("squeezed_words_is_not_the_annotation")
    if bool(r["whispered"]) != any(d.label == "whisper" for d in ann.delivery):
        fail("whispered_is_not_the_annotation")
    for kind in set(kinds) | {e.kind for e in ann.events if e.source == "sounds"}:
        if (r["tagged_text"] or "").count(f"[{kind}]") != sum(e.kind == kind for e in ann.events):
            fail("tags_in_text_are_not_the_events", kind)

    want = r["mos_mix"] if r["audio_version"] == "mix" else r["mos_vocal"]
    if r["audio_version"] not in ("mix", "vocal") or r["mos"] != want:
        fail("mos_is_not_its_version's", [r["audio_version"], r["mos"], r["mos_mix"], r["mos_vocal"]])
    if r["emotion_segment"] not in LABELS or not 0 <= (r["emotion_segment_p"] or -1) <= 1:
        fail("emotion_segment_wrong", r["emotion_segment"])
    snd = r["sounds"]
    if snd is None:
        fail("sounds_missing")
    else:
        ps = [s["p"] for s in snd]
        if ps != sorted(ps, reverse=True) or any(p < cfg.get("sounds_min_p", 0.1) - 1e-6 for p in ps) \
                or len({s["label"] for s in snd}) != len(snd):
            fail("sounds_not_sorted_floored_unique")
    return ann


def main():
    import numpy as np
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = json.loads((a.hf / "export_config.json").read_text())
    tag_class = {v["tag"]: k for k, v in SOUNDS_INLINE["classes"].items()}
    files = sorted((a.hf / "data").glob("train-*.parquet"))
    cols = [c for c in pq.read_schema(files[0]).names if c != "audio"]
    bad, eg, rows = Counter(), defaultdict(list), []
    heard = {k: Counter() for k in HEARD_AS}                      # tag kind -> rows by (source, the sounds column agrees)
    base = Counter()
    for k, f in enumerate(files):
        for r in pq.read_table(f, columns=cols).to_pylist():
            rows.append(r)
            ann = check_row(r, cfg, tag_class, bad, eg)
            if ann is None:
                continue
            labels = {s["label"] for s in r["sounds"] or []}
            for kind, names in HEARD_AS.items():
                srcs = {e.source for e in ann.events if e.kind == kind}
                hit = bool(labels & set(names))
                base[kind, hit] += not srcs
                for s in srcs if len(srcs) == 1 else (["both"] if srcs else []):
                    heard[kind][s, hit] += 1
        if (k + 1) % 12 == 0 or k + 1 == len(files):
            print(f"[consistency] {k + 1}/{len(files)} shards, {len(rows)} rows, {sum(bad.values())} disagreements",
                  flush=True)

    # the neighbours each row names: in the release, of its recording, and naming it back
    by_id = {r["id"]: r for r in rows}
    links = Counter()
    for r in rows:
        for key, back in (("prev", "next"), ("next", "prev")):
            o = r[key]
            if o is None:
                links[f"{key}_none"] += 1
            elif o not in by_id:
                links[f"{key}_not_in_release"] += 1
            elif by_id[o]["recording"] != r["recording"]:
                links[f"{key}_of_another_recording"] += 1
            elif by_id[o][back] != r["id"]:
                links[f"{key}_not_named_back"] += 1
    R = {"shards": len(files), "rows": len(rows), "disagreements": dict(bad.most_common()),
         "examples": {k: v for k, v in eg.items()}, "neighbours": dict(links)}

    # what the card prints, recomputed
    mine = stats(rows, {})
    pub = json.loads((a.hf / "stats.json").read_text())
    differ = {k: {"published": pub.get(k), "recomputed": v} for k, v in mine.items()
              if k != "examples" and json.dumps(pub.get(k), sort_keys=True) != json.dumps(v, sort_keys=True)}
    R["stats_json"] = {"keys_recomputed": len(mine) - 1, "keys_that_differ": differ}
    card = (a.hf / "README.md").read_text() if (a.hf / "README.md").exists() else ""
    h = mine["hours"]
    # as the card writes them (scripts/dataset_card.py): thousands separated, so a release over 1,000 h reads "1,586.5"
    figures = {"segments": f"{mine['segments']:,}", "hours": f"{h:,.1f}", "speakers": f"{mine['speakers']:,}",
               "ms hours": f"{mine['hours_by_language'].get('ms', 0):,.1f}",
               "en segments": f"{mine['segments_by_language'].get('en', 0):,}",
               "emilia segments": f"{mine['emilia_filter']['segments']:,}",
               "emilia hours": f"{mine['emilia_filter']['hours']:,.1f}",
               "music rows": f"{mine['sounds']['music_rows']:,}", "music hours": f"{mine['sounds']['music_hours']:,.1f}",
               "vocal rows": f"{mine['audio_version'].get('vocal', 0):,}",
               "mos median": f"{mine['mos']['50']}", "dnsmos median": f"{mine['dnsmos']['50']}",
               "breaths an hour": f"{mine['events_per_hour'].get('breathes', 0):.1f}",
               "laughs an hour": f"{mine['events_per_hour'].get('laughs', 0):.1f}",
               "laughs over speech": f"{mine['laughs_over_speech']:,}",
               "fillers an hour": f"{mine['fillers_per_hour']:.0f}",
               "windowed recordings": f"{mine['windowed']['recordings']}"}
    R["card_figures_missing_from_its_text"] = {k: v for k, v in figures.items() if card and v not in card}
    R["card_figures_checked"] = len(figures) if card else 0

    # a third model's ear: the `sounds` column (Melati's AudioSet tagger, no tag source) on the rows each tag is in
    agree = {}
    for kind, c in heard.items():
        agree[kind] = {src: {"rows": c[src, True] + c[src, False],
                             "sounds_hears_it_pct": round(100 * c[src, True] / max(1, c[src, True] + c[src, False]), 1)}
                       for src in sorted({s for s, _ in c})}
        n0 = base[kind, True] + base[kind, False]
        agree[kind]["rows without the tag"] = {"rows": n0, "sounds_hears_it_pct": round(100 * base[kind, True] / max(1, n0), 1)}
    R["sounds_column_on_tagged_rows"] = agree

    # emotion: how much of the release each label covers, and how sure the tags are
    emo_p = defaultdict(list)
    emo_words, all_words = Counter(), 0
    for r in rows:
        d = json.loads(r["annotation"])
        all_words += len(d["words"])
        for s in d["emotion"]:
            emo_p[s["label"]].append(s["conf"])
            emo_words[s["label"]] += s["last"] - s["first"] + 1
    R["emotion"] = {lab: {"spans": len(v), "words_pct": round(100 * emo_words[lab] / max(1, all_words), 2),
                          "conf": {str(p): round(float(np.percentile(v, p)), 3) for p in (10, 50, 90)},
                          "within_0.05_of_threshold_pct": round(100 * float(np.mean(
                              np.asarray(v) < cfg["emotion_thresholds"][lab] + 0.05)), 1)}
                    for lab, v in sorted(emo_p.items(), key=lambda kv: -len(kv[1]))}
    R["emotion"]["rows_with_a_span_pct"] = round(100 * sum("</" in (r["tagged_text"] or "") for r in rows) / len(rows), 1)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in R.items() if k != "examples"}, indent=1, ensure_ascii=False))
    print("examples:", json.dumps(R["examples"], ensure_ascii=False)[:3000])
    wrong = {k: v for k, v in bad.items() if k != "words_overlapping_20ms"}
    unread = {k: v for k, v in links.items() if not k.endswith("_none")}         # a neighbour nobody can read
    print("CONSISTENT" if not wrong and not differ and not R["card_figures_missing_from_its_text"] and not unread
          else "NOT_CONSISTENT", flush=True)


if __name__ == "__main__":
    main()
