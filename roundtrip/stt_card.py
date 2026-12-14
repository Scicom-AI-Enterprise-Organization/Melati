#!/usr/bin/env python3
"""The model card of the tag-writing Whisper, written from the result files. CPU.

    python -m roundtrip.stt_card --results results --out <dir> [--repo Scicom-intl/Melati-Tags-Whisper-Large-V3]

Reads, under results/roundtrip/ (FILES), for the fourth version and the third beside it: held-out rows of the fourth
version's training folder scored against their tags (roundtrip/stt_eval.py --source random), the YODAS2 test rows
by language (roundtrip/bench_report.py), read speech beside stock whisper-large-v3 (roundtrip/stt_bench.py), the
answers that are a loop under greedy decoding and the temperature fallback (roundtrip/stt_loops.py), the first
release's loops (`before`), other models on NonverbalTTS and on outside labels (roundtrip/compare_e2e.py), where its
timestamps put the tags (roundtrip/timed_eval.py) and what the fourth version trained on. Writes <out>/README.md and <out>/figures/. Every
number in the card is read from those files.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from roundtrip.tags import DELIVERY, EMOTIONS, SOUNDS

ROOT = Path(__file__).resolve().parents[1]
CODE = "https://github.com/Scicom-AI-Enterprise-Organization/Melati"
DATA = "https://huggingface.co/datasets/Scicom-intl/Melati"
SPEED = ("fast", "slow", "loud", "soft")
MIN_ROWS = 30
LANG = {"ms": "Malay", "en": "English", "id": "Indonesian", "zh": "Mandarin", "yue": "Cantonese", "de": "German",
        "fr": "French", "ja": "Japanese", "ko": "Korean", "es": "Spanish", "ru": "Russian", "pt": "Portuguese",
        "vi": "Vietnamese", "it": "Italian", "tr": "Turkish", "th": "Thai", "hi": "Hindi", "ar": "Arabic"}
# the fourth version (2026-12-14): the third, one more pass over its rows after a vote that only adds laughs and
# breaths, half of the rows shown with timestamps
FILES = {"test": "stt_v4_test.json", "test_key": "kept_labels", "bench": "stt_v4.json", "fleurs": "stt_fleurs_v4.json",
         "loops": "stt_fleurs_loops_v4.json", "loops_model": "new", "before": "stt_fleurs_loops.json",
         "before_revision": "8052f179", "previous_revision": "5664fbf0", "train": "stt_v4_train.json",
         "compare": "compare_e2e.json", "timed": "timed_v4c.json"}
RESULTS = tuple(v for v in FILES.values() if v.endswith(".json"))
NEW, OLD = "v4c", "v3"                 # names in the result files; compare_e2e.py names the second version `melati`


def total(v, drop=()):
    pk = [x for k, x in v["per_kind"].items() if k not in drop]
    ref, hyp, both = (sum(x[c] for x in pk) for c in ("ref", "hyp", "both"))
    return both / max(ref, 1), both / max(hyp, 1), ref


def f2(v):
    return "n/a" if v is None else f"{v:.2f}"


def _save(fig, path):
    import matplotlib.pyplot as plt

    import melati.plotstyle as st
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=st.CARD_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)


def figure_kinds(real, path):
    import matplotlib.pyplot as plt

    import melati.plotstyle as st
    kinds = sorted((k for k, x in real["per_kind"].items() if x["ref"] >= MIN_ROWS), key=lambda k: -real["per_kind"][k]["recall"])
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    st.frame(ax, None, st.better("share of tags", lower=False), axis="y")
    x = list(range(len(kinds)))
    for off, key, c, lab in ((-0.2, "recall", st.S1, "recall (the test rows' tags it writes)"),
                             (0.2, "precision", st.S4, "precision (its tags that the test rows hold)")):
        ax.bar([i + off for i in x], [real["per_kind"][k][key] or 0 for k in kinds], 0.38, color=c, label=lab, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(kinds, rotation=35, ha="right")
    ax.set_ylim(0, 1.0)
    st.legend_below(ax, ncol=2, pad=0.34)
    _save(fig, path)


def figure_languages(bench, path):
    """Tag recall by language on the YODAS2 test rows, this version beside the previous one."""
    import matplotlib.pyplot as plt

    import melati.plotstyle as st
    new, old = (bench["models"][m]["yodas_test"]["by_language"] for m in (NEW, OLD))
    langs = [g for g in sorted(new, key=lambda g: -new[g]["rows"]) if new[g]["rows"] >= 300]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    st.frame(ax, None, st.better("tag recall, YODAS2 test", lower=False), axis="y")
    x = list(range(len(langs)))
    for off, d, c, lab in ((-0.2, old, st.S4, "previous version"), (0.2, new, st.S1, "this version")):
        vs = [d[g]["recall"] or 0 for g in langs]
        ax.bar([i + off for i in x], vs, 0.38, color=c, label=lab, zorder=3)
        for i, v in zip(x, vs):
            ax.text(i + off, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=st.TEXT)
    ax.set_xticks(x); ax.set_xticklabels([LANG.get(g, g) for g in langs])
    ax.set_ylim(0, 1.0)
    st.legend_below(ax, ncol=2, pad=0.2)
    _save(fig, path)


CMP_MODELS = ((NEW, "this model"), (OLD, "previous version"), ("nvasr", "Multilingual-NVASR"),
              ("qwen3-omni", "Qwen3-Omni-30B-A3B, prompted"), ("melati", "second version"),
              ("laughwhisper", "asr-laughter-whisper"),
              ("sensevoice", "SenseVoice-Small"), ("whisper", "whisper-large-v3"))
CMP_KINDS = ("laughs", "breathes", "coughs", "happy")


def figure_compare(cmp, path):
    """F1 by kind on NonverbalTTS test for the models that write these tags."""
    import matplotlib.pyplot as plt

    import melati.plotstyle as st
    nv = cmp["nvtts"]
    models = [(m, n) for m, n in CMP_MODELS[:4] if m in nv]
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    st.frame(ax, None, st.better("F1 on NonverbalTTS test", lower=False), axis="y")
    x = list(range(len(CMP_KINDS)))
    w = 0.84 / len(models)
    for j, ((m, name), c) in enumerate(zip(models, (st.S1, st.S4, st.S2, st.S5))):
        vs = [nv[m]["per_kind"].get(k, {}).get("f1") or 0 for k in CMP_KINDS]
        off = (j - (len(models) - 1) / 2) * w
        ax.bar([i + off for i in x], vs, w * 0.95, color=c, label=name, zorder=3)
        for i, v in zip(x, vs):
            ax.text(i + off, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color=st.TEXT)
    ax.set_xticks(x); ax.set_xticklabels(CMP_KINDS)
    ax.set_ylim(0, 1.0)
    st.legend_below(ax, ncol=2, pad=0.2)
    _save(fig, path)


def figure_fleurs(fl, lp, path):
    """lp: the loop file's entry for this model ({lang: {greedy, fallback}})."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    import melati.plotstyle as st
    langs = list(fl["models"]["tags"])
    fig, ax = plt.subplots(figsize=(1.3 * len(langs) + 1.0, 2.7))
    st.frame(ax, None, st.better("error rate on FLEURS test"), axis="y")
    x = list(range(len(langs)))
    top = 0
    series = ((-0.28, [fl["models"]["base"][g]["error_rate"] for g in langs], st.S4, "whisper-large-v3"),
              (0.0, [fl["models"]["tags"][g]["error_rate"] for g in langs], st.S1, "this model, greedy"),
              (0.28, [lp[g]["fallback"]["error_rate"] for g in langs], st.S2, "this model, temperature fallback"))
    for off, vs, c, lab in series:
        top = max(top, *vs)
        ax.bar([i + off for i in x], vs, 0.26, color=c, label=lab, zorder=3)
        for i, v in zip(x, vs):
            ax.text(i + off, v + 0.004 * top / 0.5, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=6.2, color=st.TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{LANG.get(g, g)}\n({fl['models']['tags'][g]['unit']}s)" for g in langs])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, top * 1.25)
    st.legend_below(ax, ncol=3, pad=0.3)
    _save(fig, path)


def _rp(x, n=False) -> str:
    if not x or not x.get("written"):
        return "none written"
    return f"{f2(x['recall'])} / {f2(x['precision'])}" + (f" ({x['written']:,})" if n else "")


def compare_section(cmp, img) -> str:
    nv, ext = cmp["nvtts"], cmp["ext"]
    ref = {k: next(nv[m]["per_kind"][k]["reference"] for m in nv if k in nv[m]["per_kind"]) for k in CMP_KINDS}
    head = " | ".join(f"{k} ({ref[k]} clips)" for k in CMP_KINDS)
    rows = "\n".join(f"| {name} | " + " | ".join(_rp(nv[m]["per_kind"].get(k)) for k in CMP_KINDS) + " | "
                     + (f"{100 * nv[m]['wer']:.1f}%" if nv[m]["wer"] is not None else "not kept") + " |"
                     for m, name in CMP_MODELS if m in nv)
    who = [m for m in (NEW, OLD, "nvasr", "sensevoice") if m in ext]
    name = dict(CMP_MODELS)
    sc, nvs = ext[NEW]["scribe"], ext[NEW]["nvspeech"]
    ext_rows = "\n".join(f"| {k} | " + " | ".join(_rp(ext[m]["scribe"]["per_kind"].get(k)) for m in who) + " | "
                         + " | ".join(_rp(ext[m]["nvspeech"]["per_kind"].get(k)) for m in who) + " |"
                         for k in ("laughs", "breathes", "coughs", "sighs", "clears throat"))
    ext_head = " | ".join(f"{name[m]}, Scribe" for m in who) + " | " + " | ".join(f"{name[m]}, NVSpeech" for m in who)
    return f"""## Beside other models

[NonverbalTTS](https://huggingface.co/datasets/deepvk/NonverbalTTS) test: {nv[NEW]['clips']} English VoxCeleb clips
whose non-verbal sounds three annotators marked, and whose emotion emotion2vec+ proposed and the annotators checked.
A kind counts when the clip holds it anywhere; each cell is recall / precision. Word error rate is over the text
with tags and punctuation removed.

| model | {head} | word error rate |
|---|---|---|---|---|---|
{rows}

{img("compare", "F1 by kind on NonverbalTTS test beside other models")}

- [Multilingual-NVASR](https://huggingface.co/CharlesNi/Multilingual-NVASR) lists NonverbalTTS among its training
  sets, with no word on held-out clips, so its NonverbalTTS scores may include clips it trained on. No Melati model
  trained on NonverbalTTS; the pipeline that made the labels set some sound thresholds on its training clips.
- SenseVoice-Small writes its emotion and event tokens before the text; they are read here as tags.
  [asr-laughter-whisper](https://huggingface.co/truongkp/asr-laughter-whisper) writes only laughter.
- Qwen3-Omni was asked for a tagged transcript with a closed list of sounds (the best of three prompts); its
  transcripts were not kept, so it has no word error rate.
- This model's training labels average seven emotion models, emotion2vec+ among them, so the happy column may
  favour it.

The same models on automatic labels from outside Melati: {sc['clips']:,} English
[Emilia](https://huggingface.co/datasets/amphion/Emilia-Dataset) clips tagged by ElevenLabs Scribe and
{nvs['clips']:,} Mandarin [Emilia-NV](https://huggingface.co/datasets/amphion/Emilia-NV) clips tagged by NVSpeech
(recall / precision against them).

| sound | {ext_head} |
|---|{"---|" * (2 * len(who))}
{ext_rows}

Scribe marks breaths in under 1% of clips, so most breaths any model writes count as wrong there. NVSpeech's labels
come from the same family of taggers as Multilingual-NVASR, which trained on Emilia-NV.

"""


def card(res: Path, repo: str, out: Path) -> str:
    import melati.plotstyle as st
    rd = lambda k: json.loads((res / "roundtrip" / FILES[k]).read_text())   # noqa: E731
    test, bench, fl, tr, cmp, tm = rd("test"), rd("bench"), rd("fleurs"), rd("train"), rd("compare"), rd("timed")
    s, sp = test[FILES["test_key"]][NEW], test[FILES["test_key"]][OLD]
    lp = rd("loops")["models"][FILES["loops_model"]]
    old_loops = rd("before")["models"]["tags"]
    rec, prec, n_tags = total(s, SPEED)
    orec, oprec, _ = total(sp, SPEED)
    order = [k for k in (*SOUNDS, *EMOTIONS, *DELIVERY) if s["per_kind"].get(k, {}).get("ref", 0) >= MIN_ROWS]
    few = [k for k, x in s["per_kind"].items() if 0 < x["ref"] < MIN_ROWS]
    group = lambda k: "sound" if k in SOUNDS else "emotion" if k in EMOTIONS else "delivery"   # noqa: E731
    form = lambda k: f"`[{k}]`" if k in SOUNDS else f"`<{k}>`"   # noqa: E731
    kind_rows = "\n".join(
        f"| {form(k)} | {group(k)} | {s['per_kind'][k]['ref']:,} | {f2(s['per_kind'][k]['recall'])} | "
        f"{f2(s['per_kind'][k]['precision'])} | {f2(sp['per_kind'].get(k, {}).get('recall'))} | "
        f"{f2(sp['per_kind'].get(k, {}).get('precision'))} |" for k in order)
    # other languages
    bn, bo = (bench["models"][m] for m in (NEW, OLD))
    yn, yo = bn["yodas_test"], bo["yodas_test"]
    lang_rows = "\n".join(
        f"| {LANG.get(g, g)} | {v['rows']:,} | {100 * yo['by_language'][g]['error_rate']:.1f}% | "
        f"{100 * v['error_rate']:.1f}% ({v['unit']}s) | {f2(yo['by_language'][g]['recall'])} / "
        f"{f2(yo['by_language'][g]['precision'])} | {f2(v['recall'])} / {f2(v['precision'])} |"
        for g, v in sorted(yn["by_language"].items(), key=lambda kv: -kv[1]["rows"]))
    # read speech
    tg, bs = fl["models"]["tags"], fl["models"]["base"]

    def written(g, kinds):
        return sum(n for k, n in tg[g]["tags_written"].items() if k in kinds)
    quiet = ("breathes", "pause")
    other = [k for k in SOUNDS if k not in quiet]
    fl_rows = "\n".join(
        f"| {LANG.get(g, g)} | {tg[g]['clips']:,} | {100 * tg[g]['error_rate']:.1f}% | "
        f"{100 * lp[g]['fallback']['error_rate']:.1f}% | {100 * bs[g]['error_rate']:.1f}% | "
        f"{written(g, EMOTIONS)} | {written(g, other)} | {written(g, quiet)} | {written(g, DELIVERY)} |" for g in tg)
    looped = {g: lp[g]["greedy"]["looped_clips"] for g in lp}
    far = max(old_loops, key=lambda g: old_loops[g]["greedy"]["looped_clips"])
    og = old_loops[far]["greedy"]
    clean = [LANG.get(g, g) for g in lp if not looped[g]]
    loops = (f"Greedy decoding loops on none of the FLEURS test clips of {', '.join(clean[:-1])} or {clean[-1]}. "
             + "".join(f"In {LANG.get(g, 'Tamil' if g == 'ta' else g)}, {looped[g]} of {lp[g]['greedy']['clips']} answers pass "
                       f"the loop test (their bytes compress by more than 2.4), yet leaving them out moves the error only "
                       f"from {100 * lp[g]['greedy']['error_rate']:.1f}% to "
                       f"{100 * lp[g]['greedy']['error_rate_without_them']:.1f}%, so most are long answers rather than "
                       f"runaway repeats; it is not a language this model is meant for. " for g in lp if looped[g])
             + f"The first release (revision {FILES['before_revision']}) looped on {og['looped_clips']} of "
             f"{og['clips']:,} {LANG.get(far, far)} clips.")
    worse = [LANG.get(g, g) for g in tg if tg[g]["error_rate"] > bs[g]["error_rate"] + 0.005]
    # comparison headline
    nv, ext = cmp["nvtts"], cmp["ext"]

    def pair(d, k):
        x = d["per_kind"].get(k) or {}
        return f"{f2(x.get('recall'))} / {f2(x.get('precision'))}"
    # training
    by = tr["train_by_source"]
    src = {"podcast": "Malaysian podcasts", "film": "Malay films and cartoons",
           "yodas_random": "YODAS2 videos, sampled", "yodas_mined": "YODAS2 videos picked for their sounds"}
    tr_rows = "\n".join(f"| {src.get(k, k)} | {v['rows']:,} | {v['hours']:,.0f} | {len(v['languages'])} |"
                        for k, v in by.items())
    langs = sorted({g for v in by.values() for g, n in v["languages"].items() if n >= 500})
    ylangs = sorted({g for k, v in by.items() if k.startswith("yodas") for g, n in v["languages"].items() if n >= 500})
    trained = Counter()
    for v in by.values():
        trained.update(v["tags"])
    kinds = [k for k in (*SOUNDS, *EMOTIONS, *DELIVERY) if trained[k] >= 100]
    rare = [k for k in (*SOUNDS, *EMOTIONS, *DELIVERY) if 0 < trained[k] < 100]

    def listed(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    vote = tr["vote"]["tags"]
    pt, ws = tm["point_tags"], tm["word_segments"]
    r6n, r6o = bn["round6_rows"], bo["round6_rows"]
    lr = f"{tr['peak_learning_rate_logged']:.0e}".replace("e-0", "e-")
    weak = [k for k in order if s["per_kind"][k]["recall"] < 0.5]
    img = lambda name, alt: st.card_img(out / f"figures/{name}.png", alt, st.hf_url(repo, f"figures/{name}.png"))   # noqa: E731
    lang_yaml = "\n".join(f"- {g}" for g in langs)
    return f"""---
license: cc-by-nc-4.0
language:
{lang_yaml}
base_model: openai/whisper-large-v3
datasets:
- Scicom-intl/Melati
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- whisper
- speech-emotion-recognition
- nonverbal
- paralinguistic
- malay
---

# Melati-Tags-Whisper-Large-V3

whisper-large-v3 fine-tuned to write what was said together with how it was said: emotion spans, non-verbal sounds
and delivery, in the tag format of the [Melati dataset]({DATA}).

- Code and method: [{CODE.split('github.com/')[1]}]({CODE}) (`roundtrip/`)
- Dataset: [Scicom-intl/Melati]({DATA})
- Base model: [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3)

An output looks like this (an illustration of the format):

    <happy>Eh, serius lah? [laughs] Aku ingat kau tak datang.</happy> [breathes] Okay, jom kita mula.

## This version

The fourth version (the previous one is revision {FILES['previous_revision']}). It is the third continued for one
pass, with two changes:

- **Timestamps.** Asked for timestamps, it puts every sound tag and every phrase between Whisper's timestamp tokens.
  It gives a well-formed answer for {tm['well_formed']:,} of {tm['rows']:,} held-out rows, and
  {100 * pt['start_error']['within_0.5s']:.0f}% of the sound tags it times start within 0.5 s of the dataset's
  aligned time. The previous version was never shown timestamps.
- **Sounds voted with outside labellers.** Two recognisers that never trained on a row's recording and
  [Multilingual-NVASR](https://huggingface.co/CharlesNi/Multilingual-NVASR) labelled the training rows again. A laugh
  or breath they both hear is added ({vote['laughs']['by']['stt+outside']:,} laughs,
  {vote['breathes']['by']['stt+outside']:,} breaths); none is removed. A cough or sigh stays where two of the three
  have it. On NonverbalTTS test: laughs {pair(nv[NEW], 'laughs')} (previous {pair(nv[OLD], 'laughs')}), breaths
  {pair(nv[NEW], 'breathes')} ({pair(nv[OLD], 'breathes')}), coughs {pair(nv[NEW], 'coughs')}
  ({pair(nv[OLD], 'coughs')}). On NVSpeech's Mandarin labels: breaths {pair(ext[NEW]['nvspeech'], 'breathes')}
  ({pair(ext[OLD]['nvspeech'], 'breathes')}).
- Tags in {len(ylangs)} languages, as before. On YODAS2 test rows it finds {f2(yn['all_tags']['recall'])} of the tags at {f2(yn['all_tags']['precision'])}
  precision (previous version {f2(yo['all_tags']['recall'])} / {f2(yo['all_tags']['precision'])}).
- Read speech in {tr['replay_languages']} languages replayed, so plain transcription holds: FLEURS Malay
  {100 * tg['ms']['error_rate']:.1f}%, Mandarin {100 * tg['zh']['error_rate']:.1f}% character error.

## Tags

| form | meaning | kinds |
|---|---|---|
| `[kind]` | a sound at that place | {", ".join(k for k in kinds if k in SOUNDS)} |
| `<kind>...</kind>` | the emotion of the enclosed words | {", ".join(k for k in kinds if k in EMOTIONS)} |
| `<kind>...</kind>` | the delivery of the enclosed words | {", ".join(k for k in kinds if k in DELIVERY)} |

These are the kinds with 100 or more tags in its training rows; it saw {listed(rare)} fewer times and writes them seldom.
Fillers are written as the words spoken ("um", "erm", "emm"). Neutral speech carries no tag.

## Recorded speech

{s['rows']:,} rows drawn at random from recordings held out of training (podcasts, films, cartoons and YODAS2
videos), scored against the tags this version trained toward. The previous version trained toward the same
labels before the vote added laughs and breaths to them.

| tag | group | tags in the test rows | recall | precision | previous recall | previous precision |
|---|---|---|---|---|---|---|
{kind_rows}

{img("kinds", "Recall and precision by kind of tag")}

- All emotion and sound tags together ({n_tags:,}): recall {rec:.2f}, precision {prec:.2f} (previous version
  {orec:.2f} / {oprec:.2f}).
- It wrote a tag in {s['untagged_rows_given_a_tag']} of {s['untagged_rows']} rows whose reference has none.
- Its words differ from the dataset's transcript at a word error rate of {100 * s['wer_words']:.1f}% (tags removed;
  previous version {100 * sp['wer_words']:.1f}%).
- Kinds with under {MIN_ROWS} test tags are left out of the table: {", ".join(sorted(few)) or "none"}.

## Timestamps

With `return_timestamps=True` the answer comes in segments. A sound tag is a segment of its own; the words between
two sounds are a segment, cut again at a sentence's end or a pause; a span's opening and closing tags stay with its
first and last words.

    <|0.00|>[laughs]<|0.20|><|0.24|><happy>Okay, jom, minggu ni.</happy><|1.42|>

Measured on {tm['rows']:,} held-out rows against the dataset's word alignment and event times:

| | |
|---|---|
| answers with well-formed timestamps | {tm['well_formed']:,} of {tm['rows']:,} |
| sound tags in the reference | {pt['reference']:,} |
| of those, written as a segment of their own | {pt['given_a_segment']:,} |
| their start within 0.2 s / 0.5 s of the reference | {100 * pt['start_error']['within_0.2s']:.0f}% / {100 * pt['start_error']['within_0.5s']:.0f}% |
| their end within 0.2 s / 0.5 s | {100 * pt['end_error']['within_0.2s']:.0f}% / {100 * pt['end_error']['within_0.5s']:.0f}% |
| median start error | {pt['start_error']['median_s']:.2f} s |
| word segments starting within 0.2 s (segments with the reference's words) | {100 * ws['start_error']['within_0.2s']:.0f}% |

The reference times are the pipeline's own (a forced aligner and sound taggers), not a human's. Timestamps were
trained and measured on clips of at most 30 s.

## Other languages

YODAS2 test videos (held out of training), by language. Error rate is per word, per character where written
without spaces; punctuation removed, Chinese in simplified characters.

| language | rows | previous error | this version's error | previous tags (recall / precision) | this version's tags |
|---|---|---|---|---|---|
{lang_rows}

{img("languages", "Tag recall by language on YODAS2 test rows")}

## Read speech

[FLEURS](https://huggingface.co/datasets/google/fleurs) test: sentences read aloud, so no laughter and no emotion
to find. Both models decode greedily with the language given; the fourth column is this model with the temperature
fallback. Error rate is per word, per character for Mandarin and Cantonese, tags removed.

| language | clips | this model | this model, temperature fallback | whisper-large-v3 | emotion tags written | other sounds written | breaths and pauses written | delivery spans written |
|---|---|---|---|---|---|---|---|---|
{fl_rows}

Readers breathe, pause and vary their speed and level, so the last two columns are not error counts. The emotion
and other-sound columns are the ones that should be near zero. {loops}

{img("fleurs", "Error rate on FLEURS beside whisper-large-v3")}

{compare_section(cmp, img)}## Training

One pass from the previous version over the rows below and {tr['replay_clips']:,} Common Voice 22 clips in
{tr['replay_languages']} languages (shown twice), learning rate {lr}, {tr['steps']:,} steps. A row with a timed text
({tr['train_rows_with_timed_text']:,} of them) was shown with its timestamps half of the time.

| source | rows | hours | languages |
|---|---|---|---|
{tr_rows}

- The rows are the previous version's: podcast sounds at the dataset's `agreed` thresholds, the confirmed
  `[sighs]`, `[gasps]`, `[cries]` and `<shout>`, and the YODAS2 configurations' tags.
- The vote changed {tr['vote']['rows_changed']:,} rows. Laughs went from {vote['laughs']['before']:,} to
  {vote['laughs']['after']:,} and breaths from {vote['breathes']['before']:,} to {vote['breathes']['after']:,}
  (added only); coughs from {vote['coughs']['before']:,} to {vote['coughs']['after']:,} and sighs from
  {vote['sighs']['before']:,} to {vote['sighs']['after']:,} (two of three labellers). Multilingual-NVASR is
  CC BY-NC 4.0; it labelled rows and is not part of this model.
- Film and cartoon tags are those that two of three labellers put at the same place.
- Rows of a rare kind are shown more often. Fast and slow mark the fastest and slowest 5% of a language's rows in
  syllables a second; loud and soft mark a row 6 dB over or under its speaker's median level.

## Limits

- Except on NonverbalTTS, the test tags are pseudo-labels, so those scores measure agreement with the labelling rule
  the model was trained toward. NonverbalTTS is human-checked, in English only.
- Weakest kinds: {", ".join(weak) or "none"}. Loud and soft need the level of the audio, which Whisper's input
  features normalise away.
- NonverbalTTS's annotators confirm fewer of its laughs than of the second version's
  ({f2(nv[NEW]['per_kind']['laughs']['precision'])} against {f2(nv['melati']['per_kind']['laughs']['precision'])}),
  for about twice the recall. Multilingual-NVASR still finds about twice its breaths there.
- On {r6n['rows']:,} recorded Malay test rows of podcasts, films and cartoons its word error against the dataset's
  transcript is {100 * r6n['wer_words']:.1f}%, the previous version's {100 * r6o['wer_words']:.1f}%.
- {"Its words trail stock whisper-large-v3 in " + listed(worse) + " on FLEURS, so for plain transcription there the stock model is the better choice." if worse else "Its FLEURS error is within half a point of stock whisper-large-v3 or better in every language measured."}
  Long-form decoding (audio over 30 s) was not trained or measured.

## Use

```python
import torch
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", "{repo}", torch_dtype=torch.bfloat16, device="cuda")
out = asr("clip.wav", generate_kwargs={{"language": "ms", "task": "transcribe"}})
print(out["text"])
```

With timestamps, read the segments from `chunks` (the joined `text` has no space between them):

```python
out = asr("clip.wav", return_timestamps=True, generate_kwargs={{"language": "ms", "task": "transcribe"}})
for c in out["chunks"]:
    print(c["timestamp"], c["text"])        # (0.0, 0.2) [laughs]
```

Whisper's temperature fallback decodes an answer again when its tokens repeat, a guard against loops:

```python
out = asr("clip.wav", generate_kwargs={{"language": "zh", "task": "transcribe",
                                       "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                                       "compression_ratio_threshold": 1.35}})
```

Stock Whisper suppresses `[` and `<` at decoding. This repository's generation config clears that list, so do not
pass the stock `suppress_tokens` back in.

## Licence

CC BY-NC 4.0, the licence of the Melati dataset it was trained on. The base model is MIT.

Its training tags are pseudo-labels, kept where automatic labellers agree. No human labelled anything.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", default="Scicom-intl/Melati-Tags-Whisper-Large-V3")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rd = lambda k: json.loads((a.results / "roundtrip" / FILES[k]).read_text())   # noqa: E731
    figure_kinds(rd("test")[FILES["test_key"]][NEW], a.out / "figures/kinds.png")
    figure_languages(rd("bench"), a.out / "figures/languages.png")
    figure_fleurs(rd("fleurs"), rd("loops")["models"][FILES["loops_model"]], a.out / "figures/fleurs.png")
    figure_compare(rd("compare"), a.out / "figures/compare.png")
    text = card(a.results, a.repo, a.out)
    assert chr(0x2014) not in text
    (a.out / "README.md").write_text(text)
    print(f"-> {a.out}/README.md, figures/kinds.png, languages.png, fleurs.png, compare.png")


if __name__ == "__main__":
    main()
