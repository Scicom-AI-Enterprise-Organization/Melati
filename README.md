# Melati

**M**ultilingual **E**xpressive speech, **L**abelled for **A**ffect, **T**ags and **I**nterjections.

A speech-data pipeline in the line of [Emilia-Pipe](https://arxiv.org/abs/2501.15907), and the dataset it built from
2,234 hours of Malaysian podcasts. Every row has its words timed and its speakers marked. Its transcript carries
emotion, non-verbal sounds and fillers in [Fish Audio Drama 3](https://huggingface.co/spaces/fishaudio/Drama-3)'s
tag syntax:

```
<happy>hello [coughs] sorry, um, <fast>I just got the results</fast></happy> [laughs]
```

[Dataset](https://huggingface.co/datasets/Scicom-intl/Melati) ·
[Models](https://huggingface.co/collections/Scicom-intl/melati-6adb680852d20fe5ea6a77ae) ·
[Examples](examples/)

## Quickstart

**Read the dataset** ([`examples/dataset_quickstart.py`](examples/dataset_quickstart.py)):

```python
import io
import soundfile as sf
from datasets import Audio, load_dataset

ds = load_dataset("Scicom-intl/Melati", split="train", streaming=True).cast_column("audio", Audio(decode=False))
row = next(iter(ds))
print(row["tagged_text"])                                  # the transcript with its tags
audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))     # 24 kHz FLAC

laughs = ds.filter(lambda r: r["n_laughs"] > 0)                       # a subset is a query
talks = load_dataset("Scicom-intl/Melati", "conversations", split="train", streaming=True)   # 20 to 120 s, every speaker
```

**Transcribe with tags** ([`examples/transcribe_with_tags.py`](examples/transcribe_with_tags.py), one GPU):

```python
import torch
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", "Scicom-intl/Melati-Tags-Whisper-Large-V3",
               torch_dtype=torch.bfloat16, device="cuda")
print(asr("clip.wav", generate_kwargs={"language": "ms", "task": "transcribe"})["text"])
```

With `return_timestamps=True` each sound tag and each phrase comes back as a timed segment in `chunks`.

**Run the pipeline on your own audio** (Linux, NVIDIA GPUs; setup in [`docs/setup.md`](docs/setup.md)):

```bash
bash examples/run_pipeline.sh /path/to/audio out/
```

## What is in the dataset

| | segment rows (`default`) | conversation rows (`conversations`) |
|---|---|---|
| rows | 937,261 | 101,556 |
| hours | 1,586.5 (Malay 1,503.0, English 83.5) | 1,678.7 |
| one row is | one speaker between two pauses | 20 to 120 s as the recording ran: every speaker, pauses, overlaps |
| speakers | 41,959 | 2 or more in 52,206 rows |

Tags in the segment rows, per hour of audio: 199 fillers, 52 breaths, 30 laughs, 0.8 sniffs, 0.2 coughs, 0.1 throat
clearings, and emotion spans (happy, angry, surprised, fearful, sad). Gasps (1,326), crying (681), sighs (107) and
shouting (17 spans) are tagged only where the AudioSet taggers and a tag-writing Whisper that never trained on the
recording agree (below). Every row also keeps the timed events the tags are
rendered from, MOS and DNSMOS scores, loudness, alignment confidence and AudioSet sounds, so a filter is a query: the
Emilia-Pipe filter (3 to 30 s, DNSMOS 3 or more) keeps 483 h. Nothing was filtered out before release.

**Other languages.** 76,870 clips of [Emilia-YODAS](https://huggingface.co/datasets/Amphion/Emilia-Dataset)
(204 h, CC BY 4.0) went through the whole pipeline, each clip as a recording of its own: 127,612 rows, 182 h
(`scripts/emilia_sources.py`, `scripts/multilingual_report.py`, `results/multilingual/`). The difference from
Emilia's transcript compares two machine transcripts, so it measures agreement, not accuracy. Emilia-Pipe had
already removed most sounds that are not speech from these clips, so they carry few laughs.

| language | clips | hours kept | share kept | own language | difference from Emilia's text | alignment | breaths/h | laughs/h |
|---|---|---|---|---|---|---|---|---|
| German | 12,038 | 32.0 | 93% | 98.9% | 8.0% | 0.95 | 145 | 3.1 |
| French | 11,684 | 32.2 | 93% | 99.4% | 7.2% | 0.95 | 136 | 2.6 |
| Japanese | 20,421 | 42.0 | 82% | 99.0% | 15.7% | 0.85 | 66 | 6.4 |
| Korean | 18,875 | 44.4 | 91% | 99.0% | 9.7% | 0.96 | 58 | 2.6 |
| Mandarin | 13,852 | 31.7 | 91% | 99.3% | 14.4% | 0.93 | 55 | 2.0 |

On the FLEURS test sets, with the language given, the pipeline's transcriber has a word error rate of 5.5% in German
and 7.7% in French, and a character error rate of 11.1% in Japanese, 4.9% in Korean and 11.4% in Mandarin.
Stock whisper-large-v3 has 4.5%, 7.1%, 9.8%, 4.9% and 10.1% (`roundtrip/stt_bench.py`,
`results/multilingual/fleurs.json`).

**Whole videos.** 221 [YODAS2](https://huggingface.co/datasets/espnet/yodas2) videos (47.2 h, CC BY 3.0) that some of
those clips were cut from went whole through Melati-Pipe and Emilia2-Pipe, measured by `scripts/compare_emilia.py`
(`results/multilingual/uncut_emilia2.json`, `uncut_joined.json`). Joined rows (`melati/join.py`) put one speaker's
neighbouring segment rows back together across a pause of at most 1 s that holds no other speech.

| rows | count | share kept | median | under 3 s | first or last word cut | loudness spread (LU) |
|---|---|---|---|---|---|---|
| Emilia2-Pipe | 7,901 | 71% | 13.8 s | 18% | 52.0% | 6.2 |
| Melati, segments | 20,448 | 67% | 3.4 s | 44% | 6.1% | 3.9 |
| Melati, joined | 14,116 | 69% | 5.7 s | 30% | 6.3% | 4.2 |

Under the same taggers the whole videos give more laughs an hour than Emilia's clips of them: German 5.6 against
1.6, Japanese 16.2 against 5.7, Korean 5.5 against 0.9, Mandarin 6.6 against 2.8, French 3.6 against 3.4
(`scripts/yodas_compare.py`, `results/multilingual/uncut.json`). 3,703 more videos (612 h) gave 252,547 segment
rows (376 h: German 89.1, French 76.4, Mandarin 75.5, Korean 60.6, Japanese 53.7, English 20.5), 172,187 joined rows
(median 5.5 s) and 21,052 conversation rows (362 h), with 10.3 laughs an hour (`results/multilingual/
yodas_scale_stats.json`).

**Mined videos.** To raise the rare tags, YODAS2 is mined before the pipeline runs: the AudioSet tagger scores every
10 s of each candidate video (`scripts/yodas_mine.py`), and a variety pick takes, language by language, the videos
that add the most of the vocal sounds held least (`scripts/yodas_select.py`). The top 10% of videos hold 95 to 100% of
each sound. From 1,200 h scanned in 16 languages (German, French, Japanese, Korean, Mandarin, English, Spanish,
Russian, Portuguese, Vietnamese, Indonesian, Italian, Turkish, Thai, Hindi, Arabic), 224 h were picked and run:
100,650 segment rows (141 h, 2,537 speakers), 69,657 joined rows and 8,576 conversation rows, none failed. A row
whose language the recogniser heard in under 10% of its video is left out (8,167 rows, mostly short unclear clips)
(`results/multilingual/mine_select.json`, `mined_stats.json`). In the six languages the random videos also cover,
tags an hour of rows (`scripts/tags_by_language.py`, `results/multilingual/mined_tags.json`):

| | random videos | mined videos |
|---|---:|---:|
| laughs | 10.3 | 19.6 |
| coughs | 0.14 | 0.65 |
| clears throat | 0.17 | 0.42 |
| breathes | 100 | 146 |
| anger | 55 | 95 |
| sadness | 6.9 | 6.6 |

The mining also picked for crying, sighs, gasps and shouts. The AudioSet taggers alone agree with outside labellers on
those at kappa 0.05 to 0.16 (`results/retag/agree.json`), so the text tags them only where a tag-writing Whisper that
never trained on the recording also writes the kind in the row, the taggers giving the time
(`scripts/confirm_sounds.py`, `melati/stage_export.py` `audioset_confirm`). Each release takes the tagger threshold
where the two agree most (Cohen's kappa over every row; `build_hf_dataset.py --config`, the pack's
`export_config.json`):

| | second labeller | kappa with the taggers | `[sighs]` | `[gasps]` | `[cries]` | `<shout>` |
|---|---|---:|---:|---:|---:|---:|
| Malay (`default`) | round 3's cross-fold Whisper pair (`roundtrip/`) | 0.29 to 0.49 | 107 | 1,326 | 681 | 17 |
| YODAS2 (`yodas`) | the released tag Whisper, or a cross-fold pair continued from it on half the videos each | 0.23 to 0.55 | 334 | 780 | 33 | 17 |

The released tag Whisper alone agrees with the taggers on YODAS2 at kappa 0.31 at best, so the cross-fold pair finds
most of these; the first version of the `yodas` configurations, with
the released Whisper alone, had 221 such tags in all and the Malay release none
(`results/release/confirm_sweep.json`, `results/multilingual/confirm_sweep.json`, `confirm_sounds_*.json`). Most such
sounds still go untagged. Against the outside labellers (NVSpeech on 5,000 Emilia-NV clips, Scribe on 15,824 English
clips; `scripts/confirm_sounds.py outside`, `results/release/confirm_outside.json`), the rule at the Malay thresholds
writes a sigh in 9 clips, 4 of them marked by the outside labeller, and finds under 1% of their sighs; at the YODAS2
thresholds 17, with 8 marked. Only Scribe marks gasps: 4 of the 46 clips where the rule writes one. The two mark
crying in 5 clips and shouting in none, so those stay unmeasured.

A second test needs no outside labels (`roundtrip/confirm_rt.py`, `results/roundtrip/confirm_rt.json`): two
fine-tunes of the released TTS on the same Malay release rows and audio, one with the four kinds in the text and one
without, each asked for one tag inserted into 100 untagged test rows of each kind, with no speaker named. For sighs
(71 training rows) the frame taggers tell the asked rows from the others at AUC 0.84 against 0.64 without the tags,
and round 6's tag Whisper writes the sigh back in 13 rows against 0. Gasps (759 rows) move less, 0.61 against 0.51;
crying (219 rows) and shouting (17) stay at chance. So the sigh labels mark a sound a TTS can learn, the gasp labels
weakly, and the crying labels show no sign of it.

On FLEURS the pipeline's transcriber is within a point of stock large-v3 in the ten new
languages (Spanish 3.6% against 3.3% word error, Russian 6.3% against 6.0%), and better in Hindi (26.6% against
31.5%); Hindi and Arabic (16.4%) are weak for both (`results/multilingual/fleurs_new.json`). The mined and the random
videos are published together as the dataset's `yodas`, `yodas_joined` and `yodas_conversations` configurations
(`scripts/yodas_release.py`, `results/multilingual/yodas_release_stats.json`): 344,951 segment rows, 510 h, from 3,714
videos, CC BY 3.0 as the source. Two random videos lost their conversation rows to a damaged diarization file.

## Melati beside Emilia, Emilia2 and Emilia-NV

| | Melati | [Emilia](https://arxiv.org/abs/2501.15907) | [Emilia2](https://arxiv.org/abs/2611.13614) | [Emilia-NV](https://huggingface.co/datasets/Amphion/Emilia-NV) |
|---|---|---|---|---|
| hours | 1,587 (segments), 1,679 (conversations) | 101,654 (Emilia-Large 216k) | 229k | 573 |
| languages | Malay, English | 6 | 41 | Mandarin |
| non-verbal tags | breaths, laughs, coughs, sniffs, throat clearing, timed | none | Chinese and English only | 18 categories |
| emotion | 5 kinds, as spans over words | none | among the instruction attributes | none |
| fillers | as spoken (`um`, `erm`, `emm`) | not marked | not stated | `[Uhm]` |
| word times | every word | none | not stated | none |
| multi-speaker rows | 101,556 conversation rows | none | long-form and dialogue windows | none |
| filtered before release | no: every score is a column | 3 to 30 s, DNSMOS 3.0 or more | 0.5 to 30 s, DNSMOS | not stated |
| released | yes, CC BY-NC 4.0 | yes, CC BY-NC 4.0 | test set only | yes, CC BY-NC-SA 4.0 |

The other columns are as each paper or card states them. What follows is measured.

**The same recordings through Emilia-Pipe, Emilia2-Pipe and Melati.** Upstream Emilia-Pipe and the data stage of
Emilia2-Pipe ran on 200 Malaysian podcasts and on 12 VoxConverse recordings, whose reference speaker turns make
purity measurable (`scripts/compare_emilia.py`, `results/compare/`).

- Emilia-Pipe keeps a quarter of the podcast audio and loses almost every laugh to its separator and its filter.
  It writes MP3 at 32 kbit/s, which ends the spectrum at 8.4 kHz, and leaves a fifth of its segments peaking at
  full scale.
- Emilia2-Pipe as configured keeps 2% of the podcast audio: its recogniser drops every segment identified as
  Malay or Indonesian. With those languages kept it keeps 70% (Melati 74%), and 8% of the laughs stay audible
  (Melati 32%). It cuts a word at the start of 39% of its segments (Melati 17%) and keeps 44.1 kHz AAC, whose
  spectrum ends at 17.6 kHz (Melati: 24 kHz FLAC, 11.7 kHz). It skips any source under 24 kHz, so VoxConverse
  (16 kHz) ran with that limit lowered in a copy of its code.

<p>
  <img src="docs/figures/same_recordings_kept.png" width="49%" alt="Share of the audio, of the laughs and of the single-speaker speech each pipeline keeps">
  <img src="docs/figures/same_recordings_cut.png" width="49%" alt="Share of segments cut inside a word, peaking at full scale, or holding a second speaker">
</p>

**Melati's tags against two other labellers.** Melati ran on all 174,179 Mandarin clips of Emilia-NV, whose
transcripts carry the tags of NVSpeech's own recogniser, and on 16,017 English Emilia clips that ElevenLabs Scribe
tagged (`scripts/emilia_nv_compare.py`, `results/emilia_nv/`, `results/scribe/`). Where Melati writes a laugh or a
cough the other labeller mostly agrees. It writes fewer of them, as its thresholds are set for precision.

<p>
  <img src="docs/figures/emilia_nv.png" width="49%" alt="Melati against NVSpeech on Emilia-NV: precision and recall per kind">
  <img src="docs/figures/scribe.png" width="49%" alt="Melati against ElevenLabs Scribe on English Emilia clips: precision and recall per kind">
</p>

## Models

| model | what it does | how well |
|---|---|---|
| [Melati-Tags-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Tags-Whisper-Large-V3) | transcription with the tags written inline, in Malay, English and 16 YODAS2 languages | 0.78 of the dataset's tags on held-out recordings at 0.73 precision; YODAS2 test 0.54 / 0.67; timestamps on the tags, 86% of timed sounds within 0.5 s |
| [Expressive-Tags-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Expressive-Tags-Whisper-Large-V3) | the same, continued on acted and synthetic expressive speech (a research release) | on held-out expressive clips crying 0.81 / 0.74 and gasps 0.39 / 0.77 (Melati-Tags: 0.71 / 0.29, 0.21 / 0.28); on everyday speech one point more word error |
| [Melati-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Whisper-Large-V3) | transcription that writes nothing over non-speech | words over 0.0% of silent clips (whisper-large-v3: 61.9%) |
| [Melati-NonVerbal-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-NonVerbal-Whisper-Large-V3) | breaths, laughs and coughs with their times | 70% of breaths at 83% precision, 71% of laughs at 77% |
| [Melati-Emotion-Heads](https://huggingface.co/Scicom-intl/Melati-Emotion-Heads) | seven emotions | UAR 0.598 on held-out corpora, seven models averaged |
| [Melati-AudioSet-EAT-Large](https://huggingface.co/Scicom-intl/Melati-AudioSet-EAT-Large) | AudioSet's 527 sounds | mAP 0.515 |

Beside other models that write a transcript with tags, on NonverbalTTS's human-checked test split (359 English
clips; recall / precision at clip level, `roundtrip/compare_e2e.py`, `results/roundtrip/compare_e2e.json`).
Multilingual-NVASR lists NonverbalTTS among its training sets, so its row may include clips it trained on; no other
model here trained on them.

| model | laughs (56) | breaths (306) | coughs (29) | happy (66) | word error rate |
|---|---|---|---|---|---|
| Melati-Tags-Whisper-Large-V3 (fourth version) | 0.79 / 0.75 | 0.49 / 0.92 | 0.59 / 0.89 | 0.41 / 0.79 | 10.0% |
| Expressive-Tags-Whisper-Large-V3 | 0.70 / 0.71 | 0.44 / 0.94 | 0.59 / 0.89 | 0.44 / 0.81 | 10.2% |
| Melati-Tags-Whisper-Large-V3 (third version) | 0.79 / 0.73 | 0.44 / 0.94 | 0.45 / 0.81 | 0.47 / 0.78 | 10.1% |
| Melati-Tags-Whisper-Large-V3 (second version) | 0.36 / 0.91 | 0.21 / 0.93 | 0.28 / 0.80 | 0.45 / 0.75 | 10.0% |
| Multilingual-NVASR | 0.38 / 0.91 | 0.89 / 0.95 | 0.79 / 0.96 | 0.20 / 0.45 | 9.3% |
| Qwen3-Omni-30B-A3B, prompted | 0.39 / 0.73 | 0.13 / 0.87 | 0.17 / 0.25 | none | not kept |
| asr-laughter-whisper | 0.41 / 0.72 | none | none | none | 51.6% |
| SenseVoice-Small | none | none | none | 0.24 / 0.42 | 10.1% |
| whisper-large-v3 | none | none | none | none | 12.6% |

Each card has the full evaluation and licence. [`docs/models.md`](docs/models.md) lists every model the pipeline runs,
[`docs/pipeline.md`](docs/pipeline.md) every stage, and [`docs/emilia_bugs.md`](docs/emilia_bugs.md) what Emilia-Pipe
does to the audio and the text.

## Repository

| path | what |
|---|---|
| `examples/` | the three scripts above |
| `melati/` | the pipeline's stages; `serve/`: every model as a batching server |
| `asr/`, `emotion/`, `nonverbal/`, `audioset/` | training and evaluation of each model |
| `roundtrip/` | a TTS and a recogniser trained on the tags, checking each other |
| `scripts/`, `deploy/` | experiments and the scripts that ran them |
| `results/` | every number the paper and this page quote, as aggregate JSON |

## Licence and citation

Code: Apache-2.0. Dataset: CC BY-NC 4.0, as its source. Each model's card states its own licence.

```bibtex
@misc{zolkepli2026melati,
  title  = {Melati: Multilingual Expressive speech, Labelled for Affect, Tags and Interjections},
  author = {Husein Zolkepli},
  year   = {2026},
  note   = {Scicom (MSC) Berhad}
}
```
