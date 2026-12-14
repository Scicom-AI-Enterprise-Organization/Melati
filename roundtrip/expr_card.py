#!/usr/bin/env python3
"""The model card of the expressive tag Whisper, written from the result files. CPU.

    python -m roundtrip.expr_card --results results --out <dir> [--repo Scicom-intl/Expressive-Tags-Whisper-Large-V3]

The model is the fourth version of Melati-Tags-Whisper-Large-V3 continued on six sets of acted and synthetic
expressive speech (roundtrip/expr_sets.py), so it is a repository of its own and not a version of that one. Reads,
under results/roundtrip/ (FILES): the benches of this model and its parent (roundtrip/bench_report.py), the six
sets' held-out clips, held-out Melati rows, where its timestamps put the tags, read speech beside stock
whisper-large-v3, the loop test, what it trained on and how the sets were labelled. Writes <out>/README.md and
<out>/figures/. Every number in the card is read from those files.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from roundtrip.stt_card import CODE, DATA, LANG, _save, f2
from roundtrip.tags import DELIVERY, EMOTIONS, SOUNDS

ROOT = Path(__file__).resolve().parents[1]
PARENT = "Scicom-intl/Melati-Tags-Whisper-Large-V3"
PARENT_REVISION = "e345e39c"
FILES = {"bench": "stt_expre.json", "heldout": "stt_expre_heldout.json", "random": "stt_expre_random.json",
         "parent_random": "stt_v4_test.json", "timed": "timed_expre.json", "fleurs": "stt_fleurs_expre.json",
         "loops": "stt_fleurs_loops_expre.json", "train": "stt_expre_train.json", "confirm": "expr_confirm_v3a.json"}
RESULTS = tuple(FILES.values())
NEW, OLD = "expre", "v4c"              # names in the result files: this model, the parent's fourth version
MIN_TAGS = 30
UNNAMED = "Malay and English lines in two Malaysian voices (not public)"
SETS = (("manglish", None, "synthetic, ElevenLabs v3"),          # a set that is not public: no name, no link
        ("eleven", "laion/elevenlabs-v4-five-language-voice-acting", "synthetic, ElevenLabs v4"),
        ("gemini", "laion/gemini-2.5-pro-tts-voice-profiles", "synthetic, Gemini 2.5 Pro TTS"),
        ("gbursts", "laion/gemini_pro_25_tts_voice_acting_vocal_burst_tags", "synthetic, Gemini 2.5 Pro TTS"),
        ("vabursts", "laion/voice-acting-burst-audio", "generated voice-acting scenes"),
        ("vbasr", "TTS-AGI/vocal-burst-annotation-asr-tuning-dataset", "recorded speech with recorded bursts cut in"))


def pooled(held, model):
    """Each kind's reference, written and shared tags over the six sets' held-out clips."""
    out = {}
    for ms in held["sets"].values():
        for k, v in ms[model]["per_kind"].items():
            d = out.setdefault(k, {"ref": 0, "hyp": 0, "both": 0})
            for c in d:
                d[c] += v.get(c, 0)
    return out


def rp(d):
    if not d or not d["hyp"]:
        return "none written"
    return f"{f2(d['both'] / d['ref'] if d['ref'] else None)} / {f2(d['both'] / d['hyp'])}"


def f1(d):
    return 2 * d["both"] / (d["ref"] + d["hyp"]) if d and d["ref"] + d["hyp"] else 0.0


def figure_heldout(new, old, kinds, path):
    import matplotlib.pyplot as plt

    import melati.plotstyle as st
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    st.frame(ax, None, st.better("F1, held-out expressive clips", lower=False), axis="y")
    x = list(range(len(kinds)))
    for off, d, c, lab in ((-0.2, old, st.S4, "Melati-Tags-Whisper-Large-V3"), (0.2, new, st.S1, "this model")):
        vs = [f1(d.get(k)) for k in kinds]
        ax.bar([i + off for i in x], vs, 0.38, color=c, label=lab, zorder=3)
        for i, v in zip(x, vs):
            ax.text(i + off, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=st.TEXT)
    ax.set_xticks(x); ax.set_xticklabels(kinds, rotation=25, ha="right")
    ax.set_ylim(0, 1.0)
    st.legend_below(ax, ncol=2, pad=0.3)
    _save(fig, path)


def figure_fleurs(fl, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    import melati.plotstyle as st
    tg, bs = fl["models"]["tags"], fl["models"]["base"]
    langs = list(tg)
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    st.frame(ax, None, st.better("error rate on FLEURS test"), axis="y")
    x = list(range(len(langs)))
    top = max(max(d[g]["error_rate"] for g in langs) for d in (tg, bs))
    for off, d, c, lab in ((-0.2, bs, st.S4, "whisper-large-v3"), (0.2, tg, st.S1, "this model")):
        vs = [d[g]["error_rate"] for g in langs]
        ax.bar([i + off for i in x], vs, 0.38, color=c, label=lab, zorder=3)
        for i, v in zip(x, vs):
            ax.text(i + off, v + 0.008 * top, f"{100 * v:.1f}", ha="center", va="bottom", fontsize=5.8, color=st.TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{LANG.get(g, g)}\n({tg[g]['unit']}s)" for g in langs], fontsize=6.4)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, top * 1.2)
    st.legend_below(ax, ncol=2, pad=0.3)
    _save(fig, path)


def listed(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def card(res: Path, repo: str, out: Path) -> str:
    import melati.plotstyle as st
    rd = lambda k: json.loads((res / "roundtrip" / FILES[k]).read_text())   # noqa: E731
    bench, held, rnd, tm, fl, tr, cf = (rd(k) for k in ("bench", "heldout", "random", "timed", "fleurs", "train", "confirm"))
    prnd = rd("parent_random")["voted_labels"][OLD]
    lp = rd("loops")["models"]["new"]
    bn, bo = bench["models"][NEW], bench["models"][OLD]
    hn, ho = pooled(held, NEW), pooled(held, OLD)
    leave = next(iter(cf.values()))["leave"]
    clips = sum(ms[NEW]["rows"] for ms in held["sets"].values())
    form = lambda k: f"`[{k}]`" if k in SOUNDS else f"`<{k}>`"   # noqa: E731
    order = [k for k in (*SOUNDS, *EMOTIONS, *DELIVERY) if hn.get(k, {}).get("ref", 0) >= MIN_TAGS]
    own = [k for k in order if k in leave]
    held_rows = "\n".join(
        f"| {form(k)} | {'the set' if k in leave else 'the set and Melati-Tags'} | {hn[k]['ref']:,} | {rp(hn[k])} | {rp(ho.get(k))} |"
        for k in sorted(order, key=lambda k: (k not in leave, -hn[k]["ref"])))
    tot = lambda d, ks: {c: sum(d[k][c] for k in ks if k in d) for c in ("ref", "hyp", "both")}   # noqa: E731
    # recorded speech
    nvn, nvo = bn["nonverbaltts"], bo["nonverbaltts"]

    def cell(x):
        return "none written" if not x or not x.get("written") else f"{f2(x['recall'])} / {f2(x['precision'])}"

    def both(get):
        return f"{cell(get(bn))} | {cell(get(bo))}"
    real = [("NonverbalTTS test, laughs", lambda b: b["nonverbaltts"]["per_kind"].get("laughs")),
            ("NonverbalTTS test, breaths", lambda b: b["nonverbaltts"]["per_kind"].get("breathes")),
            ("NonverbalTTS test, coughs", lambda b: b["nonverbaltts"]["per_kind"].get("coughs")),
            ("NonverbalTTS test, happy", lambda b: b["nonverbaltts"]["per_kind"].get("happy")),
            ("NVSpeech (Mandarin), laughs", lambda b: b["outside"]["nvspeech"]["per_kind"].get("laughs")),
            ("NVSpeech (Mandarin), breaths", lambda b: b["outside"]["nvspeech"]["per_kind"].get("breathes")),
            ("Scribe (English), laughs", lambda b: b["outside"]["scribe"]["per_kind"].get("laughs")),
            ("Scribe (English), throat clearing", lambda b: b["outside"]["scribe"]["per_kind"].get("clears throat"))]
    real_rows = "\n".join(f"| {name} | {both(get)} |" for name, get in real)
    yn, yo, r6n, r6o = bn["yodas_test"]["all_tags"], bo["yodas_test"]["all_tags"], bn["round6_rows"], bo["round6_rows"]
    rn = rnd["random"]
    lost = [k for k in ("sighs", "gasps") if (r6n["per_kind"].get(k, {}).get("recall") or 0)
            < (r6o["per_kind"].get(k, {}).get("recall") or 0) - 0.05]
    lost_txt = "; ".join(f"{k} {f2(r6n['per_kind'][k]['recall'])} found against {f2(r6o['per_kind'][k]['recall'])} "
                         f"({r6o['per_kind'][k]['ref']} tags)" for k in lost)
    # read speech
    tg, bs = fl["models"]["tags"], fl["models"]["base"]
    fl_rows = "\n".join(
        f"| {LANG.get(g, g)} | {tg[g]['clips']:,} | {100 * tg[g]['error_rate']:.1f}% | {100 * bs[g]['error_rate']:.1f}% | "
        f"{tg[g]['clips_given_a_tag']} | {lp[g]['greedy']['looped_clips']} |" for g in tg)
    wr = Counter()
    for g in tg:
        wr.update(tg[g]["tags_written"])
    looped = [g for g in lp if lp[g]["greedy"]["looped_clips"]]
    clean = [LANG.get(g, g) for g in lp if g not in looped]
    loops = (f"Greedy decoding loops on none of the FLEURS test clips of {listed(clean)}."
             + "".join(f" In {LANG.get(g, g)} {lp[g]['greedy']['looped_clips']} of {lp[g]['greedy']['clips']} answers pass "
                       f"the loop test under greedy decoding and {lp[g]['fallback']['looped_clips']} with the "
                       f"temperature fallback." for g in looped))
    worse = [LANG.get(g, g) for g in tg if tg[g]["error_rate"] > bs[g]["error_rate"] + 0.005]
    # training
    by = tr["train_by_source"]
    set_rows = "\n".join(
        f"| {f'[{hub}](https://huggingface.co/datasets/{hub})' if hub else UNNAMED} | {what} | {by[s]['rows']:,} | {by[s]['hours']:,.0f} | "
        f"{', '.join(g for g, n in by[s]['languages'].items() if n >= 100)} |" for s, hub, what in SETS)
    mel = by["melati"]
    expr_rows, expr_hours = (sum(by[s][c] for s, _, _ in SETS) for c in ("rows", "hours"))
    trained = Counter()
    for v in by.values():
        trained.update(v["tags"])
    kinds = [k for k in (*SOUNDS, *EMOTIONS, *DELIVERY) if trained[k] >= 100]
    spoken = Counter()
    for v in by.values():
        spoken.update(v["languages"])
    langs = [g for g, n in spoken.most_common() if n >= 500]
    pt, ws = tm["point_tags"], tm["word_segments"]
    lr = f"{tr['peak_learning_rate_logged']:.0e}".replace("e-0", "e-")
    img = lambda name, alt: st.card_img(out / f"figures/{name}.png", alt, st.hf_url(repo, f"figures/{name}.png"))   # noqa: E731
    lang_yaml = "\n".join(f"- {g}" for g in langs)
    data_yaml = "\n".join(f"- {hub}" for _, hub, _ in SETS if hub)
    ao, an = tot(ho, own), tot(hn, own)
    return f"""---
license: cc-by-nc-4.0
language:
{lang_yaml}
base_model: {PARENT}
datasets:
- Scicom-intl/Melati
{data_yaml}
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- whisper
- speech-emotion-recognition
- nonverbal
- paralinguistic
- expressive
---

# Expressive-Tags-Whisper-Large-V3

[Melati-Tags-Whisper-Large-V3](https://huggingface.co/{PARENT}) continued on acted and synthetic expressive speech,
so that it also writes the sounds everyday talk seldom holds: crying, gasps, screams, groans, hums. Same tag
format, with timestamps. A research release.

- Code and method: [{CODE.split('github.com/')[1]}]({CODE}) (`roundtrip/expr_sets.py`, `roundtrip/README.md`)
- Parent model: [{PARENT}](https://huggingface.co/{PARENT}), revision {PARENT_REVISION}
- Tag format: the [Melati dataset]({DATA})

An output looks like this (an illustration of the format):

    <sad>I thought you'd be here. [cries] I waited all night.</sad> [gasps] Wait, is that you?

## Which model to use

- **This model** for acted, dramatic or synthetic speech. On held-out expressive clips it finds
  {f2(an['both'] / an['ref'])} of the {listed(own)} at {f2(an['both'] / an['hyp'])} precision; the parent finds
  {f2(ao['both'] / ao['ref'])} at {f2(ao['both'] / ao['hyp'])}.
- **The parent** for everyday recorded speech. This model's word error on held-out Melati rows is
  {100 * rn['wer_words']:.1f}% against {100 * prnd['wer_words']:.1f}%, and it finds
  {nvn['per_kind']['laughs']['both']} of NonverbalTTS's {nvn['per_kind']['laughs']['reference']} laughs against
  {nvo['per_kind']['laughs']['both']}.

## Tags

| form | meaning | kinds |
|---|---|---|
| `[kind]` | a sound at that place | {", ".join(k for k in kinds if k in SOUNDS)} |
| `<kind>...</kind>` | the emotion of the enclosed words | {", ".join(k for k in kinds if k in EMOTIONS)} |
| `<kind>...</kind>` | the delivery of the enclosed words | {", ".join(k for k in kinds if k in DELIVERY)} |

These are the kinds with 100 or more tags in its training rows. Fillers are written as the words spoken. Neutral
speech carries no tag.

## Expressive speech

{clips:,} clips held out of the six expressive sets (voices or recordings it never trained on), pooled. Each cell is
recall / precision.

| tag | label from | tags in the clips | this model | Melati-Tags-Whisper-Large-V3 |
|---|---|---|---|---|
{held_rows}

{img("heldout", "F1 by kind on held-out expressive clips, for the kinds the sets label themselves")}

- **Read the first {len(own)} rows.** Their labels are the sets' own: a sound a script asked for or an annotator
  marked, kept where an automatic labeller hears it.
- **The other rows favour the parent.** For those kinds the labels also hold what an earlier version of the parent
  heard in the clip, so its scores there are partly agreement with itself.

## Recorded speech

Tests whose recordings neither model trained on. Recall / precision.

| test | this model | Melati-Tags-Whisper-Large-V3 |
|---|---|---|
{real_rows}
| YODAS2 test videos, all tags | {f2(yn['recall'])} / {f2(yn['precision'])} | {f2(yo['recall'])} / {f2(yo['precision'])} |
| {r6n['rows']:,} Malay test rows, all tags | {f2(r6n['all_tags']['recall'])} / {f2(r6n['all_tags']['precision'])} | {f2(r6o['all_tags']['recall'])} / {f2(r6o['all_tags']['precision'])} |

- Word error on NonverbalTTS test: {100 * nvn['wer']:.1f}% (parent {100 * nvo['wer']:.1f}%); on the Malay test
  rows {100 * r6n['wer_words']:.1f}% ({100 * r6o['wer_words']:.1f}%); on {rn['rows']:,} held-out Melati rows
  {100 * rn['wer_words']:.1f}% ({100 * prnd['wer_words']:.1f}%).
- It wrote a tag in {rn['untagged_rows_given_a_tag']} of {rn['untagged_rows']:,} held-out rows whose reference has
  none (parent {prnd['untagged_rows_given_a_tag']}).
{"- On the Malay test rows it finds fewer of two kinds than the parent: " + lost_txt + "." if lost else ""}

## Timestamps

With `return_timestamps=True` the answer comes in segments, a sound tag a segment of its own:

    <|0.00|>[laughs]<|0.20|><|0.24|><happy>Okay, jom, minggu ni.</happy><|1.42|>

On {tm['rows']:,} held-out Melati rows, against the dataset's word alignment and event times:

| | |
|---|---|
| answers with well-formed timestamps | {tm['well_formed']:,} of {tm['rows']:,} |
| reference sound tags written as a segment of their own | {pt['given_a_segment']:,} of {pt['reference']:,} |
| their start within 0.2 s / 0.5 s of the reference | {100 * pt['start_error']['within_0.2s']:.0f}% / {100 * pt['start_error']['within_0.5s']:.0f}% |
| word segments starting within 0.2 s | {100 * ws['start_error']['within_0.2s']:.0f}% |

The six expressive sets carry no timed text, so timestamps on their kind of audio were not measured.

## Read speech

[FLEURS](https://huggingface.co/datasets/google/fleurs) test: sentences read aloud, so no laughter and no emotion
to find. Greedy decoding with the language given; error per word, per character where written without spaces.

| language | clips | this model | whisper-large-v3 | clips it gave a tag | looped answers |
|---|---|---|---|---|---|
{fl_rows}

{loops} Of the {sum(wr.values()):,} tags it wrote on these clips, {wr["breathes"] + wr["pause"]:,} are breaths
or pauses, which readers do make.

{img("fleurs", "Error rate on FLEURS beside whisper-large-v3")}

## Training

One pass from the parent's fourth version over {expr_rows:,} expressive clips ({expr_hours:,.0f} h),
{mel['rows']:,} of the parent's own training rows ({mel['hours']:,.0f} h) and {tr['replay_clips']:,} Common Voice 22
clips in {tr['replay_languages']} languages (shown twice); learning rate {lr}, {tr['steps']:,} steps. A row with a
timed text ({tr['train_rows_with_timed_text']:,}, all from the parent's rows) was shown with its timestamps half of
the time.

| set | audio | clips | hours | languages |
|---|---|---|---|---|
{set_rows}

- **One tag set.** Every source tag is mapped to a Melati kind or dropped.
- **Words.** A clip's words are the parent's transcript of it. A clip whose transcript is over
  {next(iter(cf.values()))['max_cer']} character error from its script is left out
  ({sum(v['rows'] - v['kept'] for v in cf.values()):,} of {sum(v['rows'] for v in cf.values()):,}).
- **Prompted tags.** A tag a script only asked for stays where an automatic labeller hears it: the parent,
  [Multilingual-NVASR](https://huggingface.co/CharlesNi/Multilingual-NVASR), emotion2vec+ or the clip's level.
- **Adopted tags.** Laughs, breaths, coughs, throat clearing, emotions and delivery the parent hears in a clip are
  written into its label. {listed(k.capitalize() if i == 0 else k for i, k in enumerate(leave))} are not adopted:
  the parent writes them too freely on acted speech.

## Limits

- The expressive test labels are pseudo-labels and scripts, not human annotation. NonverbalTTS is the only
  human-checked set here, in English.
- Most of the expressive audio is synthetic. How far its crying or screaming matches a person's was not measured.
- {"Its words trail stock whisper-large-v3 in " + listed(worse) + " on FLEURS." if worse else "Its FLEURS error is within half a point of stock whisper-large-v3 or better in every language measured."}
  Long-form decoding (audio over 30 s) was not trained or measured.
- Loud and soft need the level of the audio, which Whisper's input features normalise away.

## Use

```python
import torch
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", "{repo}", torch_dtype=torch.bfloat16, device="cuda")
out = asr("clip.wav", generate_kwargs={{"language": "en", "task": "transcribe"}})
print(out["text"])
```

With timestamps, read the segments from `chunks` (the joined `text` has no space between them):

```python
out = asr("clip.wav", return_timestamps=True, generate_kwargs={{"language": "en", "task": "transcribe"}})
for c in out["chunks"]:
    print(c["timestamp"], c["text"])        # (0.0, 0.2) [laughs]
```

Stock Whisper suppresses `[` and `<` at decoding. This repository's generation config clears that list, so do not
pass the stock `suppress_tokens` back in.

## Licence and terms

CC BY-NC 4.0, for research. The parent model and the Melati dataset are CC BY-NC 4.0; the base model is MIT. Part
of the training audio is synthetic speech made with ElevenLabs and Gemini text-to-speech. Each set's own terms, and
its provider's terms on the use of generated speech, apply to that audio. One set
(`laion/gemini_pro_25_tts_voice_acting_vocal_burst_tags`) states no licence.

Its training tags are pseudo-labels and scripts, kept where automatic labellers agree. No human labelled anything.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", default="Scicom-intl/Expressive-Tags-Whisper-Large-V3")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rd = lambda k: json.loads((a.results / "roundtrip" / FILES[k]).read_text())   # noqa: E731
    held = rd("heldout")
    hn, ho = pooled(held, NEW), pooled(held, OLD)
    leave = next(iter(rd("confirm").values()))["leave"]
    own = sorted((k for k in hn if k in leave and hn[k]["ref"] >= MIN_TAGS), key=lambda k: -hn[k]["ref"])
    figure_heldout(hn, ho, own, a.out / "figures/heldout.png")
    figure_fleurs(rd("fleurs"), a.out / "figures/fleurs.png")
    text = card(a.results, a.repo, a.out)
    assert chr(0x2014) not in text
    (a.out / "README.md").write_text(text)
    print(f"-> {a.out}/README.md, figures/heldout.png, fleurs.png")


if __name__ == "__main__":
    main()
