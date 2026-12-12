#!/usr/bin/env python3
"""The dataset card and its figures, from what scripts/build_hf_dataset.py measured (<hf>/stats.json) and the
thresholds the export used (<hf>/export_config.json). Runs anywhere (matplotlib only): the models' own numbers come
from $MELATI_DATA/results where a box has them, and from this repo's results/ otherwise. A release that
scripts/repack_release.py cut from a larger one (stats.json's `sample`) gets a card that says how it was chosen.

    python scripts/dataset_card.py --hf $MELATI_DATA/podcast/hf --repo Scicom-intl/Melati
"""
import os
import argparse
import json
import sys
import textwrap
from pathlib import Path

MELATI_DATA = os.environ.get("MELATI_DATA", "/root/melati/data")   # data, models, results: deploy/env.sh
REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from melati.pins import rev  # noqa: E402

RESULTS = Path(f"{MELATI_DATA}/results") if Path(f"{MELATI_DATA}/results/nonverbal").exists() else REPO_DIR / "results"

CODE = "https://github.com/Scicom-AI-Enterprise-Organization/Melati"
ASR = "Scicom-intl/Melati-Whisper-Large-V3"
EMO = "Scicom-intl/Melati-Emotion-Heads"
NV = "Scicom-intl/Melati-NonVerbal-Whisper-Large-V3"
AS = "Scicom-intl/Melati-AudioSet-EAT-Large"
AS_REV = rev(AS)                        # the weights the `sounds` column was written with
HUB = "https://huggingface.co"
TAGS_STT = "Scicom-intl/Melati-Tags-Whisper-Large-V3"
COLLECTION = f"{HUB}/collections/Scicom-intl/melati-6adb680852d20fe5ea6a77ae"
# what is on nearly every row or under most of them: named beside the chart of sounds, not drawn in it
VOICE_AND_MUSIC = ("Speech", "Male speech, man speaking", "Female speech, woman speaking", "Narration, monologue",
                   "Conversation", "Speech synthesizer", "Music")
LANG = {"ms": "Malay", "en": "English", "ta": "Tamil", "zh": "Mandarin", "none": "none"}
EVENT_NAMES = (("breathes", "breaths"), ("laughs", "laughs"), ("coughs", "coughs"), ("sniffs", "sniffs"),
               ("clears throat", "throat\nclearing"))
AUDIOSET = "BEATs+ATST-F+M2D"           # nonverbal/audioset_pass.py: PretrainedSED's three, averaged
EMOTIONS = ("happy", "sad", "angry", "surprised", "fearful")


def pf_numbers(cfg):
    """The released non-verbal model on PodcastFillers' test episodes through the pipeline, from the results files its
    own card reads (nonverbal/release.py; the versions deploy/box_nv_ship_rel4.sh shipped), laughs at the threshold
    this export tags them at (nonverbal/sweep_frames.py). RUNS ON THE BOX."""
    sys.path.insert(0, str(REPO_DIR / "nonverbal"))
    import release
    release.R = RESULTS
    n = release.Numbers("rel4", 3, "rel4f")
    out = {c: n.pf_class(n.pf, c) for c in ("laughter", "breath")}
    t, u = cfg["nv_frame_thresholds"]["laugh"], (cfg.get("audioset_thresholds") or {}).get("laugh")
    sweep = RESULTS / "nonverbal" / ("frames_sweep_pf_audioset.json" if u else "frames_sweep_pf.json")
    at = json.loads(sweep.read_text())["laugh"].get(f"{t}+audioset_{u}" if u else str(t)) if sweep.exists() else None
    if at:
        out["laughter"] = (at["recall"], at["precision_labelled"])
    return out


def audioset_numbers(cfg):
    """AudioSet's taggers at the export's thresholds (nonverbal/audioset_eval.py): on NonverbalTTS, each half of its
    clips measured at the threshold the other half chose, and whispering on Expresso's styles. RUNS ON THE BOX."""
    f = RESULTS / f"nonverbal/audioset_{AUDIOSET}.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    names = {"sniff": "sniffs", "throat_clear": "clears throat", "cough": "coughs", "laugh": "laughs"}
    out = {}
    for cls, t in (cfg.get("audioset_thresholds") or {}).items():
        halves = d["nvtts"].get(names.get(cls, cls) + "/halves")
        if halves:
            ms = [h[str(t)] for h in halves]
            out[cls] = {"p": [m["precision"] for m in ms], "r": [m["recall"] for m in ms], "ref": sum(m["ref"] for m in ms)}
    w = (cfg.get("audioset_delivery") or {}).get("whisper")
    cov = d.get("expresso", {}).get("covers_half", {}).get("whisper", {}).get(str(w)) if w else None
    if cov:
        out["whisper"] = {"found": cov["whisper"], "others": max(v for k, v in cov.items() if k != "whisper"),
                          "n_others": sum(n for k, n in d["expresso"]["utterances"].items() if k != "whisper")}
    return out


def figures(out: Path, st: dict, repo: str) -> dict:
    """The card's charts, one per file, in the preprint's style (melati/plotstyle.py); -> {name: the <img> that shows
    it on the card at the figures' common scale}. The folder is emptied first, so it holds the card's charts only."""
    from melati.plotstyle import CARD_DPI, MUTED, S1, S2, S4, S5, TEXT, better, card_img, frame, hf_url, legend_below
    import matplotlib.pyplot as plt
    thousands = plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:.0f}")
    img = {}
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for old in (out / "figures").glob("*.png"):
        old.unlink()

    def save(fig, name, alt):
        fig.savefig(out / "figures" / name, dpi=CARD_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
        plt.close(fig)
        img[name.removesuffix(".png")] = card_img(out / "figures" / name, alt,
                                                  hf_url(repo, f"figures/{name}", "dataset"))
    # 1. segment lengths
    hist = st["duration_hist"]
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    frame(ax, "segment length (s)", "segments", axis="y")
    ax.bar([i + 0.5 for i in range(len(hist))], hist, 0.9, color=S1, zorder=3)
    ax.set_xlim(0, 30)
    ax.yaxis.set_major_formatter(thousands)
    save(fig, "lengths.png", "Segment lengths")
    # 2. tags per hour of exported speech, coloured as the preprint's: non-verbal sounds, fillers, emotion spans
    names = [n for _, n in EVENT_NAMES] + ["whispered\nspans", "fillers"] + list(EMOTIONS)
    vals = [st["events_per_hour"].get(k, 0.0) for k, _ in EVENT_NAMES]
    vals += [(st.get("delivery_per_hour") or {}).get("whisper", 0.0), st["fillers_per_hour"]]
    vals += [st["emotion_spans"].get(e, 0) / st["hours"] for e in EMOTIONS]
    fig, ax = plt.subplots(figsize=(7.6, 2.5))
    frame(ax, None, "per hour of speech", axis="y")
    ax.bar(range(len(names)), vals, 0.62, color=[S1] * len(EVENT_NAMES) + [S5, S2] + [S4] * len(EMOTIONS), zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=6.8, color=TEXT)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    save(fig, "tags_per_hour.png", "Tags per hour of speech: non-verbal sounds, fillers and emotion spans")
    # 3. quality scores
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    frame(ax, better("score of the segment as exported", lower=False), "segments")
    xs = [1.05 + 0.1 * i for i in range(40)]
    for key, c, lab in (("mos_hist", S1, "SOTA-MOS"), ("dnsmos_hist", S4, "DNSMOS (Emilia's filter)")):
        ax.plot(xs, st[key], color=c, linewidth=1.6, label=lab, zorder=3)
    ax.axvline(3.0, color=MUTED, linewidth=0.8, linestyle="--")
    ax.text(3.7, ax.get_ylim()[1] * 0.9, "Emilia-Pipe keeps\nDNSMOS ≥ 3 (dashed)", fontsize=6.6, color=MUTED, va="top")
    ax.set_xlim(1, 5)
    ax.yaxis.set_major_formatter(thousands)
    legend_below(ax, ncol=2, pad=0.3)
    save(fig, "quality.png", "SOTA-MOS and DNSMOS of every segment")
    # 4. the sounds heard beside the voice and the music, each bar with its number: a linear axis, so the rare ones
    # are read off the numbers
    heard = [(k, v) for k, v in (st.get("sounds") or {}).get("heard", {}).items() if k not in VOICE_AND_MUSIC][:40]
    if heard:
        fig, ax = plt.subplots(figsize=(7.0, 0.19 * len(heard) + 0.8))
        frame(ax, "segments where the tagger hears it at 0.5 or more", None, axis="x")
        ys = range(len(heard))
        ax.barh(ys, [v for _, v in heard], 0.7, color=S1, zorder=3)
        for y, (_, v) in zip(ys, heard):
            ax.text(v, y, f" {v:,}", ha="left", va="center", fontsize=6.8, color=TEXT)
        ax.set_yticks(ys); ax.set_yticklabels([k for k, _ in heard], fontsize=7.2)
        ax.set_ylim(len(heard) - 0.4, -0.6)
        ax.set_xlim(0, max(v for _, v in heard) * 1.1)
        ax.xaxis.set_major_formatter(thousands)
        save(fig, "sounds.png", "The sounds heard most often beside speech and music")
    # 5. how long the conversation rows are, where the release has them
    cv = st.get("conversations") or {}
    if cv.get("rows"):
        hist = cv["duration_hist"]
        fig, ax = plt.subplots(figsize=(7.0, 2.3))
        frame(ax, "conversation row length (s)", "rows", axis="y")
        ax.bar([10 * i + 5 for i in range(len(hist))], hist, 9.0, color=S1, zorder=3)
        ax.set_xlim(0, 10 * len(hist))
        ax.yaxis.set_major_formatter(thousands)
        save(fig, "conversations.png", "Lengths of the conversation rows")
    return img


COLUMNS = [
    ("audio", "the segment, 24 kHz mono FLAC, cut from its first sound to its last plus 0.15 s"),
    ("id, recording, speaker", "the segment, its source recording, and the speaker within that recording"),
    ("start, end, duration", "where it sits in the source recording, in seconds"),
    ("language", "the language the transcript was decoded in ({langs}): the decoder's choice for the segment, not a "
                 "label of each word"),
    ("text", "the transcript: fillers as spoken (`um`, `erm`, `emm`), no tags"),
    ("tagged_text", "the transcript with emotion, non-verbal and sound tags"),
    ("tagged_text_hesitates", "the same, each filler written as `[hesitates]`"),
    ("annotation", "JSON: every word, non-verbal event and emotion span with its time and probability. The tagged "
                   "texts are renderings of it"),
    ("asr_text", "the transcript before fillers found in the gaps were added"),
    ("emotion_segment, emotion_segment_p", "the most probable emotion of the whole segment and its probability, "
                                           "whatever the threshold"),
    ("sounds", "AudioSet labels at 0.1 or more, highest first, as `{label, p}`"),
    ("n_events, n_breaths, n_laughs, n_coughs, n_sniffs, n_throat_clears, n_fillers, n_sound_tags",
     "counts, for filtering"),
    ("whispered", "the segment holds a whispered span"),
    ("n_dropped_words", "voiced gaps that, transcribed alone, came back as a word the transcript lacks: mostly "
                        "backchannels (`ha`, `ya`, `okay`)"),
    ("squeezed_words", "words the aligner fit into under 25 ms: text the audio does not hold"),
    ("audio_version", "`mix` (the recording itself) or `vocal` (music removed), whichever SOTA-MOS prefers"),
    ("mos, mos_vocal, mos_mix", "SOTA-MOS of the exported audio, of the separated version and of the mix"),
    ("dnsmos", "DNSMOS P.835 overall, the score Emilia filters on"),
    ("lufs, peak_db, background_db", "loudness, peak, and music level against speech"),
    ("align_score, edge_clip_start, edge_clip_end", "forced-alignment confidence; a word within 30 ms of the cut"),
    ("forced_cut, overlap_s_removed", "cut inside speech because it ran past 30 s; seconds of overlapping speech "
                                      "removed"),
    ("asr_avg_logprob, asr_fallback_t, asr_looped", "decoder confidence; the temperature a looping transcript was "
                                                    "decoded again at; a loop survived"),
    ("prev, next", "the released segments before and after it in the same recording"),
    ("source, source_title, youtube_id", "where the audio comes from"),
]
CONV_COLUMNS = [
    ("audio", "the stretch as it ran in the recording, 24 kHz mono FLAC: every speaker, the pauses kept"),
    ("id, recording, start, end, duration", "the row, its recording, and where it sits in it, in seconds"),
    ("text", "a line a turn: `<|speaker:N|>` and the turn's words, N by first appearance in the row"),
    ("tagged_text", "the same with every tag of the segments, `[pause]`, `<overlap>` and the sounds found between "
                    "segments"),
    ("annotation", "JSON: `words` (each with its `speaker`), `turns` (the words each holds), `events`, `emotion`, "
                   "`delivery` and `overlap` spans, with times from the row's start"),
    ("n_speakers, speakers, n_turns", "who is in it: the ids are the `speaker` of the `default` rows"),
    ("segments, n_segments", "the `default` rows it holds, in order"),
    ("n_added_turns", "stretches of one speaker that are in no segment (`yeah`, `okay`, the words beside an "
                      "overlap), transcribed alone"),
    ("n_overlaps, overlap_s", "stretches said while two speakers' turns both ran, written inside `<overlap>`, and "
                              "their seconds"),
    ("pause_s, longest_pause_s, n_pauses", "silence between the turns and segments; `[pause]` tags written"),
    ("unwritten_s", "speech in the row that no transcript covers"),
    ("n_events, n_between_events, n_sound_tags, n_fillers", "counts, for filtering"),
    ("language, languages", "the language most of the row was decoded in, and every one"),
    ("audio_version, mos, mos_min, align_score_min, lufs, peak_db",
     "`vocal` where a segment of the row ships with its music removed; its segments' SOTA-MOS (mean and lowest) and "
     "lowest alignment score; loudness and peak"),
    ("sounds", "the highest probability any of its segments gives each AudioSet label"),
    ("prev, next, source, source_title, youtube_id", "the rows before and after it, and where the audio comes from"),
]
# why a row is not in a release (melati.stage_export.release_drop, scripts/repack_release.py)
WHY = {"language_fallback": "decoded as Tamil or Mandarin only as a fallback: mostly Arabic chant, songs and stray "
                            "Malay",
       "language_stray": "Tamil or Mandarin in a recording mostly in another language",
       "wrong_script": "text in a script its language is not written in",
       "no_text": "no text: the aligner placed none of the words",
       "text_not_clip": "text that is not what the clip says, found by transcribing the segment again alone"}


def bullets(xs) -> str:
    return "\n".join(f"- {x}" for x in xs if x)


def table(head, rows, right=()) -> str:
    """A markdown table; `right` names the columns whose numbers sit at the right."""
    sep = ["---:" if h in right else "---" for h in head]
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in [head, sep, *rows])


def card(st: dict, cfg: dict, repo: str, pf: dict, img: dict, asn: dict) -> str:
    """The card: what the release is in two sentences, then short sections of bullets, tables and one chart each."""
    langs = [k for k in st["hours_by_language"] if k != "none"]
    hours, n = st["hours"], st["segments"]
    size = "1M<n<10M" if n >= 1e6 else "100K<n<1M" if n >= 1e5 else "10K<n<100K"
    dur = lambda h: f"{h:,.1f} h" if h >= 1 else f"{60 * h:.0f} min"  # noqa: E731
    pc = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    rng = lambda xs: (f"{100 * min(xs):.0f}%" if round(100 * min(xs)) == round(100 * max(xs))  # noqa: E731
                      else f"{100 * min(xs):.0f} to {100 * max(xs):.0f}%")
    hub = lambda r: f"[{r.split('/')[1]}]({HUB}/{r})"  # noqa: E731
    smp, proc, lo = st.get("sample"), st.get("processed") or {}, st.get("left_out") or {}
    sn = st.get("sounds") or {"music_rows": 0, "music_hours": 0.0, "music_by_audio_version": {}}
    heard, tcx = sn.get("heard") or {}, proc.get("text_check")
    example = (st.get("examples") or [{"id": "none", "tagged_text": ""}])[0]
    source = f"[{st['source']}]({HUB}/datasets/{st['source']})"

    # what the release is
    if smp:
        here, everywhere = sn["labels_heard"], smp["of"]["audioset_labels"] + 1     # the picker leaves Speech out
        about = [f"A sample: {st['release_recordings']:,} of the {proc['recordings']:,} recordings processed so far. A "
                 "full release will follow, and the columns, tags and numbers may change with it.",
                 "Picked for the variety of its sounds: "
                 + (f"all {everywhere}" if here >= everywhere else f"{here} of the {everywhere}")
                 + " AudioSet labels heard at 0.5 or more anywhere in the processed recordings are here, where as many "
                 f"recordings taken at random hold {smp['by_chance']['audioset_labels'] + 1}.",
                 "So a sheep, a siren or applause is far more common here than in podcasts at large, and no rate on "
                 "this card describes the source."]
        recordings = (f"{st['release_recordings']:,} of the {proc['recordings']:,} processed "
                      f"({st['source_recordings']:,} in the source)")
    else:
        about = [] if st.get("complete") else [
            f"Work in progress: {st['release_recordings']:,} of the source's {st['source_recordings']:,} recordings, "
            f"{st['blocks_packed']} of its {st['blocks']} shards. The columns, tags and numbers may change as it "
            "grows."]
        recordings = (f"{st['release_recordings']:,} of {st['source_recordings']:,} "
                      f"({st.get('release_source_hours') or 0:,.0f} h; {st['empty_source_files']} of the source's "
                      "files are empty)")
    about.append("No score is filtered on: every measurement is a column, and a subset is a query.")
    shards = (f"inline in {st['shards']} parquet shards ({st['parquet_gib']} GiB)" if st.get("shards")
              else "inline in the parquet shards")
    data = [("recordings", recordings), ("segments", f"{n:,}"), ("hours", f"{hours:,.1f}"),
            *[(LANG.get(k, k), f"{dur(st['hours_by_language'][k])}, {st['segments_by_language'][k]:,} segments")
              for k in langs],
            ("speaker ids", f"{st['speakers']:,}, per recording"), ("audio", f"24 kHz mono FLAC, {shards}"),
            ("beside the shards", "`stats.json` (every number on this card), `export_config.json` (every threshold)")]

    # the tags: how each is written, how often, and what was measured
    ev, sph = st["events_per_hour"], st.get("sound_tags_per_hour") or {}
    nvt = lambda c: (f"{rng(asn[c]['p'])} precise, {rng(asn[c]['r'])} found (NonverbalTTS)"  # noqa: E731
                     if c in asn else "")
    wh = asn.get("whisper")
    top = sorted(sph, key=lambda k: -sph[k])
    sound_form = (", ".join(f"`[{k}]`" for k in top[:3]) + (f" and {len(top) - 3} more" if len(top) > 3 else "")
                  ) or "none yet"
    tags = [
        ("emotion", "`<happy>...</happy>`, also sad, angry, surprised, fearful",
         f"{sum(st['emotion_spans'].get(e, 0) for e in EMOTIONS) / hours:.1f}",
         "0.74 to 0.82 precise at a podcast's assumed label rate (nEMO, NonverbalTTS)"),
        ("breath", "`[breathes]`", f"{ev.get('breathes', 0):.1f}",
         f"{pc(pf['breath'][0])} found, {pc(pf['breath'][1])} precise (PodcastFillers)"),
        ("laugh", "`[laughs]`", f"{ev.get('laughs', 0):.1f}",
         f"{pc(pf['laughter'][0])} found, {pc(pf['laughter'][1])} precise (PodcastFillers)"),
        ("sniff", "`[sniffs]`", f"{ev.get('sniffs', 0):.2f}", nvt("sniff")),
        ("cough", "`[coughs]`", f"{ev.get('coughs', 0):.2f}", nvt("cough")),
        ("throat clearing", "`[clears throat]`", f"{ev.get('clears throat', 0):.2f}", nvt("throat_clear")),
        ("whispering", "`<whisper>...</whisper>`", f"{(st.get('delivery_per_hour') or {}).get('whisper', 0):.2f}",
         f"covers {pc(wh['found'])} of Expresso's whispered utterances, {pc(wh['others'])} of its other styles"
         if wh else ""),
        *[(name, form, f"{rate:.2f}", "where the AudioSet taggers and a tag-writing Whisper that never trained on the "
           "recording both put it in the segment; not measured")
          for name, form, rate in (("sigh", "`[sighs]`", ev.get("sighs", 0)), ("gasp", "`[gasps]`", ev.get("gasps", 0)),
                                   ("crying", "`[cries]`", ev.get("cries", 0)),
                                   ("shouting", "`<shout>...</shout>`",
                                    (st.get("delivery_per_hour") or {}).get("shout", 0)))
          if rate],
        ("filler", "`um`, `erm`, `emm`; `[hesitates]` in `tagged_text_hesitates`", f"{st['fillers_per_hour']:.0f}", ""),
        ("sound", sound_form, f"{sum((st.get('sound_tags') or {}).values()) / hours:.1f}",
         "0.9 precise on AudioSet's time-stamped clips; not measured on podcasts")]
    tag_notes = [
        "Every tag is a rendering of time-stamped events kept in `annotation`, so another tag format needs no "
        "re-annotation.",
        "A tag is written only where its precision was measured on labelled speech no model trained on, at a threshold "
        "chosen on other labelled speech"
        + (", or (sighs, gasps, crying, shouting) where two labellers agree, at the threshold where they agree most"
           if ev.get("gasps") else "") + ". Every threshold is in `export_config.json`.",
        "Neutral is untagged, and disgust is never tagged.",
        f"{st['laughs_over_speech']:,} of the laughs are over speech.",
        "The NonverbalTTS figures are for AudioSet's taggers alone." if "sniff" in asn or "cough" in asn else "",
        f"{len(cfg['sounds_inline'])} sounds can be written as a tag, each at 0.5 or more and music at 0.8. The voice, "
        "the room and the channel are never written as a sound."]

    # the `sounds` column
    sounds_section = "" if not heard else "\n\n".join([
        "## Sounds", img.get("sounds", ""), bullets([
            "`sounds` holds every AudioSet label the tagger gives a segment at 0.1 or more, as `{label, p}`.",
            f"{sn['labels_heard']} labels are heard at 0.5 or more, {sn['labels_heard_in_5_rows']} of them in five "
            "segments or more. The chart leaves out the voice and the music "
            f"({', '.join(f'{k} {heard[k]:,}' for k in ('Speech', 'Music') if k in heard)}).",
            f"The tagger is [{AS.split('/')[1]}]({HUB}/{AS}/tree/{AS_REV}) at revision `{AS_REV[:7]}`, which wrote "
            "the column. Its main branch holds a later version.",
            "Its precision on podcasts is not measured. A label on a handful of segments is as likely a mishearing as "
            "a sound, so listen before counting on it.",
            f"Music is heard in {sn['music_rows']:,} segments ({sn['music_hours']:,.1f} h). "
            f"{sn['music_by_audio_version'].get('mix', 0):,} of them keep it, mostly faint under the voice: the "
            "separator heard no background there."]),
        "<details>\n<summary>Every label heard at 0.5 or more, with its segments</summary>\n\n"
        + ", ".join(f"{k} ({v:,})" for k, v in heard.items()) + "\n\n</details>"])

    # the conversation rows, where the release has them
    cv = st.get("conversations") or {}
    conv_section = ""
    if cv.get("rows"):
        said = ", ".join(f"`{k}`" for k in list(cv.get("added_turn_words") or {})[:5])
        found = ", ".join(f"{v:,} `[{k}]`" for k, v in sorted(cv["between_events"].items(), key=lambda kv: -kv[1]))
        eg = (cv.get("examples") or [None])[0]
        conv_section = "\n\n".join(x for x in [
            "## Conversations", img.get("conversations", ""), bullets([
                f"A second configuration, `conversations`: {cv['rows']:,} rows, {cv['hours']:,.1f} h. A row is a "
                f"stretch of a recording as it ran, {cfg['conv_min_s']:.0f} to {cfg['conv_max_s']:.0f} s, with every "
                "speaker in it and the pauses between them.",
                f"{cv['two_or_more']['rows']:,} rows ({cv['two_or_more']['hours']:,.1f} h) hold two speakers or more"
                + (". The rest are one speaker talking on, across their own pauses."
                   if cv["two_or_more"]["rows"] < cv["rows"] else "."),
                f"They hold {100 * cv['share_of_segment_hours']:.0f}% of the segments' speech, and what no segment "
                f"does: {cv['added_turns']:,} stretches of one speaker ({said}), {cv['overlaps']:,} where two "
                f"speakers talk at once, {cv['pause_hours']:,.1f} h of pauses, {cv['pauses_tagged']:,} of them written as "
                f"`[pause]`" + (f", and {found} found between segments." if found else "."),
                f"A row ends at a pause over {cfg['conv_max_pause_s']:g} s, or at speech whose transcript does not fit "
                "it, so the text accounts for the speech in the audio.",
                "A word goes to the speaker whose turn holds it. Words inside `<overlap>` were said while two "
                "turns ran, and stay with the speaker of the words before them: some are the other speaker's.",
                "The added stretches, the overlaps and the sounds between segments are decided by the same models "
                "and thresholds as the segments'. Nothing has been measured on them alone."]),
            ("```\n" + "\n".join(textwrap.fill(line, 96, break_long_words=False, break_on_hyphens=False)
                                 for line in eg["tagged_text"].split("\n")) + "\n```") if eg else "",
            f"Row `{eg['id']}`, {eg['duration']:.0f} s." if eg else "",
            f"""```python
talks = load_dataset("{repo}", "conversations", split="train", streaming=True)
two = talks.filter(lambda r: r["n_speakers"] >= 2 and r["n_overlaps"] == 0)
```""",
            "<details>\n<summary>Columns of `conversations`</summary>\n\n"
            + table(("column", "what"), [(", ".join(f"`{x.strip()}`" for x in a.split(",")), b)
                                         for a, b in CONV_COLUMNS]) + "\n\n</details>"] if x)

    # the tags a second model wrote too, where the release has that configuration (scripts/roundtrip_release.py)
    rt = st.get("roundtrip") or {}
    rt_section = ""
    if rt.get("rows"):
        kp = (json.loads((RESULTS / "roundtrip/kappa_crossfold.json").read_text())["kinds"]
              if (RESULTS / "roundtrip/kappa_crossfold.json").exists() else {})
        dl = (json.loads((RESULTS / "roundtrip/delivery_round3.json").read_text())["paired"]
              if (RESULTS / "roundtrip/delivery_round3.json").exists() else {})
        from roundtrip.tags import EMOTIONS as scoped
        shape = lambda k: f"`<{k}>`" if k in scoped or k == "whisper" else f"`[{k}]`"   # noqa: E731
        measured = ("" if not dl else
                    " A synthesiser trained on them speaks a row {:+.2f} syllables a second for `<fast>` and {:+.2f} "
                    "for `<slow>`, and {:+.1f} dB for `<loud>` and {:+.1f} dB for `<soft>`, against the same row "
                    "without the tag.".format(dl["fast"]["rate"]["median"], dl["slow"]["rate"]["median"],
                                              dl["loud"]["loud"]["median"], dl["soft"]["loud"]["median"]))
        dv = rt["delivery"]
        rt_section = "\n\n".join([
            "## Round trip", bullets([
                f"A third configuration, `roundtrip`: one row a segment ({rt['rows']:,}), joined to the segments by "
                f"`id`, {rt['parquet_mib']:,.0f} MiB with no audio. Its `confirmed_text` is the segment's words with "
                "only the tags a second model wrote too.",
                "The second model is whisper-large-v3 fine-tuned to write the tags on half of the recordings and "
                "then run on the other half, so it never trained on the recording it labels. A tag stays where both "
                "put the same kind at the same place. Nobody labelled anything by hand.",
                f"{rt['rows_with_a_tag']:,} rows keep a tag. {rt['far_from_reference']:,} rows whose second "
                "transcript is too far from the first keep their words and no confirmed tag.",
                "The tags are drawn from a wider set than `tagged_text` writes (pauses, sadness, crying), so a kind "
                "can be here and not there. Kappa is the agreement of the two labellers over rows: prefer the kinds "
                "at 0.4 or more.",
                f"`<fast>` ({dv['fast']:,} rows) and `<slow>` ({dv['slow']:,}) wrap the {rt['settings']['rate_pct']:g}% "
                f"of each language's rows with the most and the fewest syllables a second, `<loud>` ({dv['loud']:,}) "
                f"and `<soft>` ({dv['soft']:,}) the rows {rt['settings']['loud_db']:g} dB from their speaker's median "
                "level. `syllable_rate` and `level_db` hold the measurements for every row." + measured,
                f"`split` is the round trip's own: {rt['test_rows']:,} `test` rows of recordings neither model "
                f"trained on. How it was run and what it returned: [roundtrip]({CODE}/tree/main/roundtrip)."]),
            table(("tag", "written as", "kept", "of the candidates", "kappa"),
                  [(k, shape(k), f"{v['tags']:,}", f"{v['candidates']:,}",
                    f"{kp[k]['kappa']:.2f}" if k in kp and kp[k].get("kappa") is not None else "")
                   for k, v in rt["kinds"].items()], right=("kept", "of the candidates", "kappa")),
            f"""```python
rt = load_dataset("{repo}", "roundtrip", split="train")
confirmed = dict(zip(rt["id"], rt["confirmed_text"]))
```"""])

    # the tags drawn again at thresholds set by agreement with outside labellers (scripts/agreed_release.py)
    ag = st.get("agreed") or {}
    ag_section = ""
    if ag.get("rows"):
        from roundtrip.tags import EMOTIONS as scoped_ag
        shape_ag = lambda k: f"`<{k}>`" if k in scoped_ag else f"`[{k}]`"   # noqa: E731
        kap = lambda v: "" if v is None else f"{v:.2f}"   # noqa: E731
        ag_section = "\n\n".join([
            "## Agreed tags", bullets([
                f"A fourth configuration, `agreed`: one row a segment ({ag['rows']:,}), joined to the segments by "
                f"`id`, {ag['parquet_mib']:,.0f} MiB with no audio. `agreed_text` is the segment's words with tags "
                "drawn again from the same model outputs at new thresholds.",
                "Each threshold gives the highest kappa against two outside labellers: NVSpeech's tags on Emilia-NV "
                "and ElevenLabs Scribe's on English Emilia-YODAS. Nobody labelled anything by hand.",
                f"A kind ships when an independent labeller agrees with it at kappa {ag['settings']['floor']:g} or "
                f"more, and no outside labeller agrees under {ag['settings']['outside_floor']:g}. The held-out "
                "labellers are two Whispers, each trained on half of the recordings and run on the other half.",
                "Sighs, gasps and crying fail the outside check. They, pauses and sadness are only in `tagged_text`. "
                f"{ag['rows_with_a_tag']:,} rows carry a tag. The 3 rows of one recording whose files were damaged "
                "are left out."]),
            table(("tag", "written as", "agreed", "in `tagged_text`", "held-out kappa", "outside kappa"),
                  [(k, shape_ag(k), f"{v['tags']:,}", f"{v['released_tags']:,}",
                    " / ".join(f"{x:.2f}" for x in v["heldout_kappa"]), kap(v["outside_kappa"]))
                   for k, v in ag["kinds"].items()], right=("agreed", "in `tagged_text`")),
            f"""```python
ag = load_dataset("{repo}", "agreed", split="train")
agreed = dict(zip(ag["id"], ag["agreed_text"]))
```"""])

    # Emilia-YODAS clips in other languages through the same pipeline (scripts/multilingual_release.py)
    ml = st.get("multilingual") or {}
    ml_section = ""
    if ml.get("rows"):
        names = {"de": "German", "fr": "French", "ja": "Japanese", "ko": "Korean", "zh": "Mandarin", "en": "English"}
        pct = lambda v: "" if v is None else f"{100 * v:.1f}%"   # noqa: E731
        ml_section = "\n\n".join([
            "## Other languages", bullets([
                f"A fifth configuration, `multilingual`: {ml['rows']:,} segments, {ml['hours']:,.1f} h, the same "
                f"columns as `default`. It is {ml['clips']:,} clips ({ml['clip_hours']:,.0f} h) of "
                f"[Emilia-YODAS]({HUB}/datasets/{ml['source']}) in {len(ml['languages'])} languages, each run "
                "through the whole pipeline as a recording of its own.",
                "Emilia-Pipe had already cut these clips and removed most sound that is not speech, so they carry "
                "fewer laughs than the podcasts.",
                "CER compares Melati's transcript with Emilia's for the same clip, after removing tags and "
                "punctuation. Both are machine transcripts, so it measures agreement.",
                f"Licence: {ml['source_licence']}, as the source. Credit Emilia (He et al., 2024) when using it."]),
            table(("language", "clips", "hours kept", "own language", "CER vs Emilia", "alignment", "breaths/h",
                   "laughs/h"),
                  [(names.get(k, k), f"{v['clips']:,}", f"{v['row_hours']:,.1f}", pct(v["own_language_share"]),
                    pct(v["cer_vs_emilia"]), f"{v['align_median']:.2f}", f"{v['tags_per_hour'].get('breathes', 0):.1f}",
                    f"{v['tags_per_hour'].get('laughs', 0):.1f}") for k, v in ml["languages"].items()],
                  right=("clips", "hours kept", "own language", "CER vs Emilia", "alignment", "breaths/h", "laughs/h")),
            f"""```python
ml = load_dataset("{repo}", "multilingual", split="train")
ja = ml.filter(lambda r: r["language"] == "ja")
```"""])

    # whole YODAS2 videos picked for their vocal sounds (scripts/yodas_release.py)
    yo = st.get("yodas") or {}
    yo_section = ""
    if yo.get("languages"):
        names = {"de": "German", "fr": "French", "ja": "Japanese", "ko": "Korean", "zh": "Mandarin", "en": "English",
                 "es": "Spanish", "ru": "Russian", "pt": "Portuguese", "vi": "Vietnamese", "id": "Indonesian",
                 "it": "Italian", "tr": "Turkish", "th": "Thai", "hi": "Hindi", "ar": "Arabic"}
        seg, joi, con = yo["yodas"], yo["yodas_joined"], yo["yodas_conversations"]
        pk = yo.get("packs") or {}
        four = {k: round(sum(v["per_hour"].get(t, 0) * v["hours"] for v in yo["languages"].values()))
                for k, t in (("[sighs]", "sighs"), ("[gasps]", "gasps"), ("[cries]", "cries"), ("<shout>", "shout"))}
        weak = [names.get(k, k) for k, v in yo["languages"].items() if v["fleurs"] and v["fleurs"]["error_rate"] > 0.15]
        cols = ("language", "videos", "segments", "hours", "breaths/h", "laughs/h", "anger/h", "happiness/h",
                "sadness/h", "FLEURS error")
        yo_section = "\n\n".join([
            "## YODAS2 videos", bullets([
                f"Whole [YODAS2]({HUB}/datasets/{yo['source']}) videos ({yo['videos']:,}) in {len(yo['languages'])} "
                "languages, run through the whole pipeline.",
                *([f"{pk['mined']['videos']:,} videos ({pk['mined']['yodas']['hours']:,.0f} h of segments) were picked "
                   f"with an AudioSet tagger for laughs, coughs, crying and other vocal sounds; "
                   f"{pk['random']['videos']:,} ({pk['random']['yodas']['hours']:,.0f} h) were taken as they come. "
                   "Shard names say which (`train-mined-*`, `train-random-*`)."]
                  if {"mined", "random"} <= set(pk) else []),
                f"`yodas`: {seg['rows']:,} segments, {seg['hours']:,.1f} h, {yo['speakers']:,} speakers, the same "
                "columns as `default`.",
                f"`yodas_joined`: one speaker's neighbouring segments joined across pauses of at most 1 s, "
                f"{joi['rows']:,} rows, {joi['hours']:,.1f} h, median {joi['median_s']:.1f} s.",
                f"`yodas_conversations`: {con['rows']:,} rows, {con['hours']:,.1f} h, as `conversations`.",
                "The three hold the same speech cut three ways, so do not add their hours together.",
                "FLEURS error is the transcriber's on read speech, by word (by character in Japanese, Korean, Mandarin "
                "and Thai)." + (f" It is high in {' and '.join(weak)}, so expect wrong words there." if weak else ""),
                f"Sighs, gasps, crying and shouting are tagged only where the AudioSet taggers and a tag-writing "
                f"Whisper that never trained on the video (the [released one]({HUB}/{TAGS_STT}), or one of two "
                "trained on the other half of the videos) both put the kind in the row: "
                + ", ".join(f"`{k}` {n:,}" for k, n in four.items()) + " tags. So most of them are missed.",
                "No outside labeller has checked the tags in these languages.",
                f"Licence: {yo['source_licence']}, as the source. `youtube_id` names each row's video."]),
            table(cols,
                  [(names.get(k, k), f"{v['videos']:,}", f"{v['rows']:,}", f"{v['hours']:,.1f}",
                    *(f"{v['per_hour'].get(t, 0):.1f}" for t in ("breathes", "laughs", "angry", "happy", "sad")),
                    f"{100 * v['fleurs']['error_rate']:.1f}%" if v["fleurs"] else "")
                   for k, v in yo["languages"].items()], right=cols[1:]),
            f"""```python
yo = load_dataset("{repo}", "yodas", split="train", streaming=True)
es = yo.filter(lambda r: r["language"] == "es")
```"""])

    # subsets
    ef, sf_ = st["emilia_filter"], st.get("strict_filter")
    eg_sound = next((k for k in ("Dog", "Clapping", "Applause", "Vehicle") if k in heard),
                    next((k for k in heard if k not in VOICE_AND_MUSIC), "Music"))
    use_notes = [
        f"`emilia_like`, the core of Emilia-Pipe's filter: {ef['segments']:,} segments, {ef['hours']:,.1f} h.",
        f"`strict` adds SOTA-MOS at least 3, no word cut at an edge, fewer than two squeezed words and alignment at "
        f"least 0.8: {sf_['segments']:,} segments, {sf_['hours']:,.1f} h." if sf_ else "",
        f"Medians: SOTA-MOS {st['mos'].get('50')}, DNSMOS {st['dnsmos'].get('50')}.",
        "Where the separator heard music, a segment is exported with the music removed when SOTA-MOS scores that "
        f"higher: {st['audio_version'].get('vocal', 0):,} segments (`audio_version` is `vocal`). Speech and vocal "
        "sounds are kept, so the laughs and breaths stay."]

    # how it was built
    pipeline = [
        ("music separation, only where PANNs Cnn14 hears background", f"[DBS-TIGER]({HUB}/JusperLee/DBS-TIGER-DnR)"),
        ("who spoke when", f"[Who-Spoke-When-Over-the-Phone]({HUB}/Scicom-intl/"
                           "Who-Spoke-When-Over-the-Phone-Whisper-Large-V3-Merged)"),
        ("single-speaker segments, cut only in pauses", "Silero VAD"),
        ("transcription", hub(ASR)),
        ("word times", f"[Where-Words-Begin-and-End]({HUB}/Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3)"),
        ("quality", "SOTA-MOS (24 kHz), DNSMOS P.835"),
        ("breaths, laughs, coughs", f"{hub(NV)}: a gap head between words, a frame head every 0.1 s"),
        ("sniffs, throat clearing, whispering, more laughs and coughs",
         "[PretrainedSED](https://github.com/fschmid56/PretrainedSED)'s BEATs, ATST-F and M2D on AudioSet's "
         "time-stamped labels, averaged"),
        ("emotion", f"seven models averaged over phrases between pauses: {hub(EMO)} on five frozen encoders, "
                    "MERaLiON-SER, emotion2vec+"),
        ("fillers", "the ASR model's own words, and voiced gaps transcribed alone"),
        ("sounds", f"{hub(AS)} says which, PretrainedSED's taggers and a frame head say where")]

    # what is not in it
    if smp:
        rpt, mine = proc.get("repeated") or {}, lo.get("text_not_clip")
        out_rows = [(WHY.get(k, k), v["segments"], v["hours"]) for k, v in (proc.get("left_out") or {}).items()]
        if tcx:
            out_rows.append((WHY["text_not_clip"], tcx["not_their_clip"], tcx["hours"]))
        if rpt.get("segments"):
            out_rows.append((f"{rpt['recordings']} recordings that are another recording's audio again",
                             rpt["segments"], rpt["hours"]))
        over = f", over the {proc['recordings']:,} recordings processed"
        out_notes = [
            f"Text that is not what the clip says: the ASR server had answered some requests with the transcript of "
            f"another request in flight beside it. {tcx['heard_again']:,} segments were transcribed again one at a "
            f"time, every suspect one (alignment under 0.7, two or more squeezed words, over 25 letters a second) and "
            f"{tcx['other_rows']:,} taken at random." if tcx else "",
            f"{mine['segments']:,} of those segments ({dur(mine['hours'])}) were in this sample's recordings."
            if mine else "",
            "This release replaces that of 2026-10-27, which still held them." if tcx else ""]
    else:
        out_rows, over, out_notes = [(WHY.get(k, k), v["segments"], v["hours"]) for k, v in lo.items()], "", []
    out_rows = [(a, f"{b:,}", dur(c)) for a, b, c in sorted(out_rows, key=lambda r: -r[1])]
    left_out = "" if not out_rows else "\n\n".join(x for x in (
        "## Left out", f"Only rows whose transcript cannot be what was said{over}:",
        table(("why", "segments", "audio"), out_rows, right=("segments", "audio")), bullets(out_notes)) if x)

    w, tf = st.get("windowed") or {}, st.get("text_forms")
    limits = [
        "Transcripts, speakers, tags and scores are model output. Tag precision was measured on English speech (and "
        "Polish, for emotion), not yet on Malay.",
        f"About {100 * tcx['of_them_other'] / tcx['other_rows']:.1f}% of rows may still carry text that is not what "
        f"was said: of the {tcx['other_rows']:,} taken at random and transcribed again, {tcx['of_them_other']} came "
        "back as other words (short unclear clips, numbers written two ways, a few English sentences written as their "
        "Malay translation)." if tcx else "",
        f"Segments are cut at pauses, so many are short: {100 * sum(st['duration_hist'][:3]) / max(1, n):.0f}% are "
        "under 3 s.",
        f"Numbers are written as digits ({100 * tf['with_digit'] / max(1, n):.1f}% of segments hold one) and acronyms "
        f"as capitals ({100 * tf['with_acronym'] / max(1, n):.1f}%), not as they are said." if tf else "",
        "Speaker ids hold within one recording only"
        + (f", and within one ten-minute window in the {w['recordings']:,} recordings ({w['hours']:,.0f} h) diarized "
           "in windows." if w.get("recordings") else "."),
        "Coughs, sniffs, throat clearing and whispering are tagged only where precise, so most are missed. "
        + ("Sighs, gasps, crying and shouting only where two labellers agree, so most of them are missed too. Humming "
           "and singing are not tagged." if ev.get("gasps") else
           "Sighs, gasps, crying, humming, singing and shouting are not tagged."),
        "The five emotion heads on the Hub were trained again: the ones that tagged these rows were not kept.",
        f"Licence: CC BY-NC 4.0, as the [source]({HUB}/datasets/{st['source']}). The audio belongs to its owners and "
        "is shared for non-commercial research."]

    front = "\n".join([
        "---", "license: cc-by-nc-4.0", "language:",
        *[f"- {k}" for k in dict.fromkeys([*langs, *(ml.get("languages") or {}), *(yo.get("languages") or {})])],
        "pretty_name: Melati",
        "size_categories:", f"- {size}", "task_categories:", "- text-to-speech", "- automatic-speech-recognition",
        "- audio-classification", "tags:", "- speech", "- emotion", "- non-verbal", "- laughter", "- breath",
        "- filler", "- audioset", "- podcast", "- malaysian", "configs:", "- config_name: default", "  data_files:",
        "  - split: train", "    path: data/train-*",
        *(["- config_name: conversations", "  data_files:", "  - split: train", "    path: conversations/train-*"]
          if cv.get("rows") else []),
        *(["- config_name: roundtrip", "  data_files:", "  - split: train", "    path: roundtrip/train-*"]
          if rt.get("rows") else []),
        *(["- config_name: agreed", "  data_files:", "  - split: train", "    path: agreed/train-*"]
          if ag.get("rows") else []),
        *(["- config_name: multilingual", "  data_files:", "  - split: train", "    path: multilingual/train-*"]
          if ml.get("rows") else []),
        *([x for c in ("yodas", "yodas_joined", "yodas_conversations") for x in (
            f"- config_name: {c}", "  data_files:", "  - split: train", f"    path: {c}/train-*")]
          if yo.get("languages") else []), "---"])
    blocks = [
        front,
        "# Melati",
        "**M**ultilingual **E**xpressive speech, **L**abelled for **A**ffect, **T**ags and **I**nterjections. "
        f"{hours:,.0f} hours of Malaysian podcast speech in {n:,} segments, each with its transcript, word times, "
        "speaker, quality scores and tags for emotion, non-verbal sounds, whispering, fillers and the sounds around "
        "the speech.",
        bullets([
            f"Code, every model's evaluation and the comparison with [Emilia-Pipe](https://arxiv.org/abs/2501.15907) "
            f"on the same recordings: [Melati on GitHub]({CODE})",
            f"Source: {source}, the podcasts behind [Malaysian-Emilia]({HUB}/datasets/mesolitica/Malaysian-Emilia)",
            f"Models: {hub(ASR)} · {hub(NV)} · {hub(EMO)} · {hub(AS)} · [Melati collection]({COLLECTION})"]),
        "```\n" + textwrap.fill(example["tagged_text"], 96, break_long_words=False, break_on_hyphens=False) + "\n```",
        f"Segment `{example['id']}`, in [Fish Audio Drama 3]({HUB}/spaces/fishaudio/Drama-3)'s tag syntax.",
        "## Data", bullets(about), table(("", ""), data), img["lengths"],
        "## Tags", img["tags_per_hour"],
        table(("tag", "written as", "an hour", "measured"), tags, right=("an hour",)), bullets(tag_notes),
        sounds_section,
        "## Use",
        f"""```python
from datasets import load_dataset

ds = load_dataset("{repo}", split="train", streaming=True)
row = next(iter(ds))
audio = row["audio"]["array"]           # 24 kHz
print(row["tagged_text"], row["language"], row["mos"])

emilia_like = ds.filter(lambda r: 3 <= r["duration"] <= 30 and (r["dnsmos"] or 0) >= 3)
strict = emilia_like.filter(lambda r: (r["mos"] or 0) >= 3 and (r["align_score"] or 0) >= 0.8
                            and r["squeezed_words"] < 2
                            and not r["edge_clip_start"] and not r["edge_clip_end"])
laughs = ds.filter(lambda r: r["n_laughs"] > 0)
hears = lambda r, label: any(s["label"] == label and s["p"] >= 0.5 for s in r["sounds"] or [])
with_sound = ds.filter(lambda r: hears(r, "{eg_sound}"))
no_music = ds.filter(lambda r: not hears(r, "Music"))
```""",
        bullets(use_notes), img["quality"],
        conv_section,
        rt_section,
        ag_section,
        ml_section,
        yo_section,
        "## Columns",
        table(("column", "what"), [(", ".join(f"`{x.strip()}`" for x in a.split(",")),
                                    b.replace("{langs}", ", ".join(f"`{k}`" for k in langs))) for a, b in COLUMNS]),
        "## Pipeline", table(("stage", "model"), pipeline),
        left_out,
        "## Limits", bullets(limits),
        "## Citation",
        """```bibtex
@misc{zolkepli2026melati,
  title  = {Melati: Multilingual Expressive speech, Labelled for Affect, Tags and Interjections},
  author = {Zolkepli, Husein},
  year   = {2026},
  note   = {Scicom (MSC) Berhad}
}
```"""]
    return "\n\n".join(b for b in blocks if b) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--repo", default="Scicom-intl/Melati")
    args = ap.parse_args()
    st = json.loads((args.hf / "stats.json").read_text())
    if (args.hf / "roundtrip" / "stats.json").exists():
        st["roundtrip"] = json.loads((args.hf / "roundtrip" / "stats.json").read_text())
    if (args.hf / "agreed" / "stats.json").exists():
        st["agreed"] = json.loads((args.hf / "agreed" / "stats.json").read_text())
    if (args.hf / "multilingual" / "stats.json").exists():
        st["multilingual"] = json.loads((args.hf / "multilingual" / "stats.json").read_text())
    if (args.hf / "yodas" / "stats.json").exists():
        st["yodas"] = json.loads((args.hf / "yodas" / "stats.json").read_text())
    cfg = json.loads((args.hf / "export_config.json").read_text())
    img = figures(args.hf, st, args.repo)
    (args.hf / "README.md").write_text(card(st, cfg, args.repo, pf_numbers(cfg), img, audioset_numbers(cfg)))
    print(f"card -> {args.hf / 'README.md'}")


if __name__ == "__main__":
    main()
