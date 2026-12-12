#!/usr/bin/env python3
"""The model card of the tag-writing Whisper, written from the round trip's result files. CPU.

    python -m roundtrip.stt_card --results results --out <dir> [--repo Scicom-intl/Melati-Tags-Whisper-Large-V3]

Reads, under results/roundtrip/ (FILES): the model on recorded test rows (roundtrip/stt_eval.py), read speech beside
stock whisper-large-v3 (roundtrip/stt_bench.py), the answers that are a loop and the same clips under a decoding guard
(roundtrip/stt_loops.py), what round 6 trained on (round6_join.json) and what the last pass added (the read speech
replayed, scratch summary of the run); `before` is the first release's loop count, for the note on what changed.
Writes <out>/README.md and <out>/figures/. Every number in the card is read from those files.
"""
import argparse
import json
from pathlib import Path

from roundtrip.tags import DELIVERY, EMOTIONS, SOUNDS

ROOT = Path(__file__).resolve().parents[1]
CODE = "https://github.com/Scicom-AI-Enterprise-Organization/Melati"
DATA = "https://huggingface.co/datasets/Scicom-intl/Melati"
SPEED = ("fast", "slow", "loud", "soft")
MIN_ROWS = 30
LANG = {"ms": "Malay", "en": "English", "id": "Indonesian", "zh": "Mandarin", "yue": "Cantonese"}
# the second release (2026-12-08): round 6's Whisper, one more pass with read speech in 77 languages
FILES = {"score": "score_round6_sttzh.json", "fleurs": "stt_fleurs_zh.json", "loops": "stt_fleurs_loops_zh.json",
         "loops_model": "new", "join": "round6_join.json", "replay": "stt_zh_replay.json",
         "before": "stt_fleurs_loops.json", "before_revision": "8052f179", "compare": "compare_e2e.json"}
RESULTS = tuple(v for v in FILES.values() if v.endswith(".json"))


def rp(x):
    p = x.get("precision")
    return f"{x['recall']:.2f}", "n/a" if p is None else f"{p:.2f}"


def total(v, drop=()):
    pk = [x for k, x in v["per_kind"].items() if k not in drop]
    ref, hyp, both = (sum(x[c] for x in pk) for c in ("ref", "hyp", "both"))
    return both / ref, both / hyp, ref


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
    for off, key, c, lab in ((-0.2, "recall", st.S1, "recall (the dataset's tags it writes)"),
                             (0.2, "precision", st.S4, "precision (its tags that the dataset holds)")):
        ax.bar([i + off for i in x], [real["per_kind"][k][key] or 0 for k in kinds], 0.38, color=c, label=lab, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(kinds, rotation=35, ha="right")
    ax.set_ylim(0, 1.0)
    st.legend_below(ax, ncol=2, pad=0.34)
    _save(fig, path)


CMP_MODELS = (("melati", "this model"), ("qwen3-omni", "Qwen3-Omni-30B-A3B, prompted"),
              ("sensevoice", "SenseVoice-Small"), ("whisper", "whisper-large-v3"))
CMP_KINDS = ("laughs", "breathes", "coughs", "happy")


def figure_compare(cmp, path):
    """F1 by kind on NonverbalTTS test for the models that write tags."""
    import matplotlib.pyplot as plt

    import melati.plotstyle as st
    nv = cmp["nvtts"]
    models = [(m, n) for m, n in CMP_MODELS[:3] if m in nv]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    st.frame(ax, None, st.better("F1 on NonverbalTTS test", lower=False), axis="y")
    x = list(range(len(CMP_KINDS)))
    w = 0.8 / len(models)
    for j, ((m, name), c) in enumerate(zip(models, (st.S1, st.S2, st.S4))):
        vs = [nv[m]["per_kind"].get(k, {}).get("f1") or 0 for k in CMP_KINDS]
        off = (j - (len(models) - 1) / 2) * w
        ax.bar([i + off for i in x], vs, w * 0.95, color=c, label=name, zorder=3)
        for i, v in zip(x, vs):
            ax.text(i + off, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=st.TEXT)
    ax.set_xticks(x); ax.set_xticklabels(CMP_KINDS)
    ax.set_ylim(0, 1.0)
    st.legend_below(ax, ncol=3, pad=0.2)
    _save(fig, path)


def _rp(x, n=False) -> str:
    if not x or not x.get("written"):
        return "none written"
    f = lambda v: "n/a" if v is None else f"{v:.2f}"   # noqa: E731
    return f"{f(x['recall'])} / {f(x['precision'])}" + (f" ({x['written']:,})" if n else "")


def compare_section(cmp, img) -> str:
    nv, ext = cmp["nvtts"], cmp["ext"]
    def cell(m, k):
        return _rp(nv[m]["per_kind"].get(k))
    ref = {k: next(nv[m]["per_kind"][k]["reference"] for m in nv if k in nv[m]["per_kind"]) for k in CMP_KINDS}
    head = " | ".join(f"{k} ({ref[k]} clips)" for k in CMP_KINDS)
    rows = "\n".join(f"| {name} | " + " | ".join(cell(m, k) for k in CMP_KINDS) + " | "
                      + (f"{100 * nv[m]['wer']:.1f}%" if nv[m]["wer"] is not None else "not kept") + " |"
                      for m, name in CMP_MODELS if m in nv)
    def ox(m, who, k):
        return _rp(ext[m][who]["per_kind"].get(k), n=True)
    sc, nvs = ext["melati"]["scribe"], ext["melati"]["nvspeech"]
    ext_rows = "\n".join(f"| {k} | {ox('melati', 'scribe', k)} | {ox('sensevoice', 'scribe', k)} | "
                          f"{ox('melati', 'nvspeech', k)} | {ox('sensevoice', 'nvspeech', k)} |"
                          for k in ("laughs", "coughs", "breathes", "sighs", "clears throat"))
    return f"""## Beside other models

[NonverbalTTS](https://huggingface.co/datasets/deepvk/NonverbalTTS) test: {nv['melati']['clips']} English VoxCeleb
clips whose non-verbal sounds three annotators marked, and whose emotion emotion2vec+ proposed and the annotators
checked. None of these models trained on it. A kind counts when the clip holds it anywhere; each cell is recall /
precision. Word error rate is over the text with tags and punctuation removed.

| model | {head} | word error rate |
|---|---|---|---|---|---|
{rows}

{img("compare", "F1 by kind on NonverbalTTS test beside other models")}

- SenseVoice-Small writes its emotion and event tokens before the text; they are read here as tags.
- Qwen3-Omni was asked for a tagged transcript with a closed list of sounds (the best of three prompts); its
  transcripts were not kept, so it has no word error rate.
- This model's training labels average seven emotion models, emotion2vec+ among them, so the happy column may
  favour it. The pipeline that made them set some sound thresholds on NonverbalTTS's training clips, never its test
  clips.
- NVSpeech's own tagger (Multilingual-NVASR) and NV-Bench are gated and were not available to compare.

The same models on automatic labels from outside Melati: {sc['clips']:,} English
[Emilia](https://huggingface.co/datasets/amphion/Emilia-Dataset) clips tagged by ElevenLabs Scribe and
{nvs['clips']:,} Mandarin [Emilia-NV](https://huggingface.co/datasets/amphion/Emilia-NV) clips tagged by NVSpeech
(recall / precision against them, and in brackets the clips given the tag).

| sound | this model, Scribe | SenseVoice-Small, Scribe | this model, NVSpeech | SenseVoice-Small, NVSpeech |
|---|---|---|---|---|
{ext_rows}

Scribe marks breaths in under 1% of clips, so most of the breaths this model writes count as wrong there. Mandarin
tags were not part of its training, and it finds few of NVSpeech's.

"""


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
              (0.28, [lp[g]["fallback"]["error_rate"] for g in langs], st.S2,
               "this model, temperature fallback"))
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


def card(res: Path, repo: str, out: Path) -> str:
    import melati.plotstyle as st
    rd = lambda k: json.loads((res / "roundtrip" / FILES[k]).read_text())   # noqa: E731
    s6, fl, jn, rp_ = rd("score")["real"], rd("fleurs"), rd("join"), rd("replay")
    lp = rd("loops")["models"][FILES["loops_model"]]
    old = rd("before")["models"]["tags"]
    pod, expr = jn["0"]["train"], jn["1"]["train"]
    rec, prec, n_tags = total(s6, SPEED)
    order = [k for k in (*SOUNDS, *EMOTIONS, *DELIVERY) if s6["per_kind"].get(k, {}).get("ref", 0) >= MIN_ROWS]
    few = [k for k, x in s6["per_kind"].items() if 0 < x["ref"] < MIN_ROWS]
    group = lambda k: "sound" if k in SOUNDS else "emotion" if k in EMOTIONS else "delivery"   # noqa: E731
    form = lambda k: f"`[{k}]`" if k in SOUNDS else f"`<{k}>`"   # noqa: E731
    kind_rows = "\n".join(f"| {form(k)} | {group(k)} | {s6['per_kind'][k]['ref']:,} | {rp(s6['per_kind'][k])[0]} | "
                          f"{rp(s6['per_kind'][k])[1]} |" for k in order)
    tg, bs = fl["models"]["tags"], fl["models"]["base"]
    def written(g, kinds):
        return sum(n for k, n in tg[g]["tags_written"].items() if k in kinds)
    quiet = ("breathes", "pause")
    other = [k for k in SOUNDS if k not in quiet]
    fl_rows = "\n".join(
        f"| {LANG.get(g, g)} | {tg[g]['clips']:,} | {100 * tg[g]['error_rate']:.1f}% | "
        f"{100 * lp[g]['fallback']['error_rate']:.1f}% | {100 * bs[g]['error_rate']:.1f}% | "
        f"{written(g, EMOTIONS)} | {written(g, other)} | {written(g, quiet)} | {written(g, DELIVERY)} |" for g in tg)
    looped = {g: lp[g]["greedy"]["looped_clips"] for g in tg}
    far = max(old, key=lambda g: old[g]["greedy"]["looped_clips"])
    og, of_ = old[far]["greedy"], old[far]["fallback"]
    names = [LANG.get(g, g) for g in tg]
    loops = ((f"Greedy decoding loops on none of these clips ({', '.join(names[:-1])} and {names[-1]}). " if not any(looped.values())
              else f"Greedy decoding loops on {sum(looped.values())} of these clips. ")
             + f"The first release (revision {FILES['before_revision']}) repeated one filler syllable up to the token limit in "
             f"{og['looped_clips']} of the {og['clips']:,} {LANG.get(far, far)} clips, {100 * og['error_rate']:.1f}% "
             f"{fl['models']['tags'][far]['unit']} error greedy and {100 * of_['error_rate']:.1f}% with the temperature fallback; "
             f"this one is {100 * tg[far]['error_rate']:.1f}% greedy. Stock whisper-large-v3 is still better at plain "
             f"{LANG.get(far, far)} ({100 * bs[far]['error_rate']:.1f}%).")
    by_lang = rp_["replay_by_language"]
    lr = f"{rp_['peak_learning_rate_logged']:.0e}".replace("e-0", "e-")
    chars = " and ".join(LANG.get(g, g) for g in tg if tg[g]["unit"] == "character")
    worse = [LANG.get(g, g) for g in tg if g not in ("ms", "en") and tg[g]["error_rate"] > bs[g]["error_rate"]]
    better = [LANG.get(g, g) for g in tg if g not in ("ms", "en") and tg[g]["error_rate"] <= bs[g]["error_rate"]]
    trail = (f"Its words trail stock whisper-large-v3 in {' and '.join(worse)}"
             + (f" (not in {' and '.join(better)})" if better else "")
             + ", so for plain transcription in such a language the stock model is the better choice.")
    weak = [k for k in order if s6["per_kind"][k]["recall"] < 0.6]
    img = lambda name, alt: st.card_img(out / f"figures/{name}.png", alt, st.hf_url(repo, f"figures/{name}.png"))   # noqa: E731
    return f"""---
license: cc-by-nc-4.0
language:
- ms
- en
- zh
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

## Tags

| form | meaning | kinds |
|---|---|---|
| `[kind]` | a sound at that place | {", ".join(k for k in order if k in SOUNDS)} |
| `<kind>...</kind>` | the emotion of the enclosed words | {", ".join(k for k in order if k in EMOTIONS)} |
| `<kind>...</kind>` | the delivery of the enclosed words | {", ".join(k for k in order if k in DELIVERY)} |

Fillers are written as the words spoken ("um", "erm", "emm"). Neutral speech carries no tag.

## Recorded speech

{s6['rows']:,} rows from recordings held out of training, scored against the dataset's own tags.

| tag | group | tags in the test rows | recall | precision |
|---|---|---|---|---|
{kind_rows}

{img("kinds", "Recall and precision by kind of tag")}

- All emotion and sound tags together ({n_tags:,}): recall {rec:.2f}, precision {prec:.2f}.
- It wrote a tag in {s6['untagged_rows_given_a_tag']} of {s6['untagged_rows']} rows whose reference has none.
- Its words differ from the dataset's transcript at a word error rate of {100 * s6['wer_words']:.1f}% (tags removed).
- Kinds with under {MIN_ROWS} test rows are left out of the table: {", ".join(sorted(few))}.

## Read speech

[FLEURS](https://huggingface.co/datasets/google/fleurs) test: sentences read aloud, so no laughter and no emotion
to find. Both models decode greedily with the language given; the third column is this model with the temperature
fallback. Error rate is per word (per character for {chars}), tags removed.

| language | clips | this model | this model, temperature fallback | whisper-large-v3 | emotion tags written | other sounds written | breaths and pauses written | delivery spans written |
|---|---|---|---|---|---|---|---|---|
{fl_rows}

Readers breathe, pause and vary their speed and level, so the last two columns are not error counts. The emotion
and other-sound columns are the ones that should be near zero.

{loops}

{img("fleurs", "Error rate on FLEURS beside whisper-large-v3")}

{compare_section(rd("compare"), img)}## Training

- Full fine-tune of whisper-large-v3 on {pod['rows']:,} podcast rows ({pod['hours']:,.0f} h, Malay and English) of
  the Melati dataset, then one more epoch with {expr['rows']:,} rows ({expr['hours']:,.0f} h) from Malay films and
  cartoons added.
- Then one pass over {rp_['tagged_rows']:,} of those tagged rows and {rp_['replay_clips']:,} clips of read speech in
  {rp_['replay_languages']} languages from Common Voice 22 ({by_lang['zh']:,} Mandarin, written in simplified characters),
  so the decoder keeps the languages it reads without tags. Learning rate {lr}, {rp_['steps']} steps.
- Podcast tags are the pipeline's tags that a recogniser trained on other recordings wrote again. Film and cartoon
  tags are those that two of three labellers (the pipeline and two such recognisers) put at the same place.
- Rows of a rare kind are shown more often. Fast and slow mark the fastest and slowest 5% of a language's rows in
  syllables a second; loud and soft mark a row 6 dB over or under its speaker's median level.

## Limits

- The tags of the recorded test rows are pseudo-labels, so those scores measure agreement with the labelling rule
  the model was trained toward. Only the NonverbalTTS scores are against human labels, and only in English.
- Weakest kinds: {", ".join(weak)}. Loud and soft need the level of the audio, which Whisper's input features
  normalise away.
- Its tags were trained on Malay and English only, in segments of 1 to 30 s of Malaysian podcasts, films and
  cartoons, and are not measured in other languages. {trail}
  Long-form decoding with timestamps was not trained or measured.
- The tags hold no time stamps. The dataset's rows carry timed events; this model writes their rendering as text.

## Use

```python
import torch
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", "{repo}", torch_dtype=torch.bfloat16, device="cuda")
out = asr("clip.wav", generate_kwargs={{"language": "ms", "task": "transcribe"}})
print(out["text"])
```

For audio outside Malay and English, Whisper's temperature fallback decodes an answer again when its tokens repeat,
a guard against loops:

```python
out = asr("clip.wav", generate_kwargs={{"language": "zh", "task": "transcribe",
                                       "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                                       "compression_ratio_threshold": 1.35}})
```

Stock Whisper suppresses `[` and `<` at decoding. This repository's generation config clears that list, so do not
pass the stock `suppress_tokens` back in.

## Licence

CC BY-NC 4.0, the licence of the Melati dataset it was trained on. The base model is MIT.

Its training tags are pseudo-labels, kept where two automatic labellers agree. No human labelled anything.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", default="Scicom-intl/Melati-Tags-Whisper-Large-V3")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rd = lambda k: json.loads((a.results / "roundtrip" / FILES[k]).read_text())   # noqa: E731
    figure_kinds(rd("score")["real"], a.out / "figures/kinds.png")
    figure_fleurs(rd("fleurs"), rd("loops")["models"][FILES["loops_model"]], a.out / "figures/fleurs.png")
    figure_compare(rd("compare"), a.out / "figures/compare.png")
    text = card(a.results, a.repo, a.out)
    assert chr(0x2014) not in text
    (a.out / "README.md").write_text(text)
    print(f"-> {a.out}/README.md, figures/kinds.png, figures/fleurs.png")


if __name__ == "__main__":
    main()
