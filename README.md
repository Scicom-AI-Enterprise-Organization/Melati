# Melati

**M**ultilingual **E**xpressive speech, **L**abelled for **A**ffect, **T**ags and **I**nterjections.

An in-the-wild speech-data pipeline in the line of [Emilia-Pipe](https://arxiv.org/abs/2501.15907), and the dataset it
builds. Every segment carries word times, speaker turns, quality scores and tags for **emotion**, **non-verbal sounds**
and **fillers**, written in [Fish Audio Drama 3](https://huggingface.co/spaces/fishaudio/Drama-3)'s tag syntax:

```
<happy>hello [coughs] sorry, um, <fast>I just got the results</fast></happy> [laughs]
```

The tags are a rendering of time-stamped events (word times, event onsets and offsets, emotion spans), which are kept
in every row, so a different target format never needs re-annotation.

## The dataset

[Scicom-intl/Melati](https://huggingface.co/datasets/Scicom-intl/Melati): every recording of
[malaysia-ai/malaysian-podcast-youtube](https://huggingface.co/datasets/malaysia-ai/malaysian-podcast-youtube)
(19,092 Malaysian podcasts, about 2,200 hours) through the pipeline below, one row per segment with its 24 kHz FLAC
inline, CC BY-NC 4.0 as its source. The first release holds 6,912 of the recordings: 355,477 segments, 591 hours of
Malay and English (`results/dataset/stats.json`). It is published in shards of 64 recordings, and its card counts what
is there.

```bash
bash deploy/box_full.sh                  # every recording through front to fill, on serve/cluster.json
bash deploy/box_full_publish_loop.sh     # pack what has finished, check it, upload it; again every 6 h, and once at the end
python scripts/full_progress.py ...      # how far it is; scripts/cluster_load.py: where the GPU time goes
```

## Models

Every model the pipeline runs is public except one you train yourself (see Getting started): the frame head behind the
inline sound tags. Each card has the full evaluation and the licence; the headline numbers are here, each beside what
its card compares it with.

Released with Melati:

| model | what it does | stage | how well | licence |
|---|---|---|---|---|
| [Melati-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Whisper-Large-V3) | transcription that writes nothing over audio with no speech in it | asr, fill | words written over 0.0% of silent clips and 1.3% of music (whisper-large-v3: 61.9%, 99.0%); Malaysian speech WER 21.6% (23.4%) | CC BY-NC 4.0 |
| [Melati-NonVerbal-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-NonVerbal-Whisper-Large-V3) | breaths, laughs and coughs, with their times | tag | PodcastFillers' test episodes: 70% of breaths found at 83% precision, 71% of laughs at 77%; AMI's test meetings: 35% of coughs at 84% | non-commercial research |
| [Melati-Emotion-Heads](https://huggingface.co/Scicom-intl/Melati-Emotion-Heads) | seven emotions: the five heads averaged with MERaLiON-SER and emotion2vec+ | tag | UAR on 7,791 held-out clips 0.485 to 0.557 a head, 0.598 the seven averaged (the two public classifiers: 0.529); each tag at 72 to 84% precision | non-commercial research, and each training corpus's own terms |
| [Melati-Emotion-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Emotion-Whisper-Large-V3) | seven emotions: the Whisper head trained on the nine corpora whose licence explicitly allows a derivative | not run | UAR 0.538 on the same clips | non-commercial research |
| [Melati-Tags-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Tags-Whisper-Large-V3) | transcription with the tags written inline: emotion spans, sounds, speed and loudness | not run: the round trip's recogniser (`roundtrip/`) | recorded test rows: 0.82 of the dataset's emotion and sound tags at 0.92 precision; FLEURS Malay WER 8.9% (whisper-large-v3 8.0%); Malay and English only | CC BY-NC 4.0 |
| [Melati-AudioSet-EAT-Large](https://huggingface.co/Scicom-intl/Melati-AudioSet-EAT-Large) | which of AudioSet's 527 sounds a clip holds | sounds | mAP 0.515 on AudioSet's evaluation set; 0.512 for v4, which the sounds stage pins (EAT-large: 0.495) | MIT |
| [Melati-AudioSet-Ensemble](https://huggingface.co/Scicom-intl/Melati-AudioSet-Ensemble) | six AudioSet taggers averaged | not run: on podcasts it tags more sounds than EAT-Large | mAP 0.522 | MIT |

Scicom's models it runs:

| model | what it does | stage | how well | licence |
|---|---|---|---|---|
| [Who-Spoke-When-Over-the-Phone-Whisper-Large-V3-Merged](https://huggingface.co/Scicom-intl/Who-Spoke-When-Over-the-Phone-Whisper-Large-V3-Merged) | speaker turns | diar | DER 8.7% on hand-marked call-centre calls, 14.5% on CallHome English (pyannote community-1: 25.3%, 19.4%) | CC BY-NC 4.0 |
| [Where-Words-Begin-and-End-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3) | where every word starts and ends | align | word-boundary error 11.7 ms on FA-Bench's TIMIT core test (MFA 3.4: 21.8 ms), 16.0 ms on Switchboard's phone calls (36.5 ms) | CC BY-NC 4.0 |
| [SOTA-MOS](https://huggingface.co/Scicom-intl/SOTA-MOS) | mean opinion score, 1 to 5 | quality | AudioMOS 2025 Track 3: SRCC 0.803 by clip and 0.968 by system (the challenge's winner: 0.742, 0.955) | MIT |

<p>
  <img src="https://huggingface.co/Scicom-intl/Melati-Whisper-Large-V3/resolve/cdbb981c6ce8d87b338ed9503ef9a51f24a2a6aa/figures/hallucination.png" width="49%" alt="Melati-Whisper-Large-V3: clips with any words written over audio with no speech in it">
  <img src="https://huggingface.co/Scicom-intl/Melati-NonVerbal-Whisper-Large-V3/resolve/24e22aab38b70a73c901784ed407fec083772d4e/figures/podcastfillers.png" width="49%" alt="Melati-NonVerbal-Whisper-Large-V3: laughs and breaths found, and how precise, on PodcastFillers' test episodes">
  <img src="https://huggingface.co/Scicom-intl/Melati-Emotion-Whisper-Large-V3/resolve/7eaf9692a2f4ce7b124944d3419a94cf274a9f5c/figures/held_out.png" width="49%" alt="Emotion: unweighted average recall on 7,791 held-out clips">
  <img src="https://huggingface.co/Scicom-intl/Melati-AudioSet-EAT-Large/resolve/82762af3cdcfae80bbc964074184c0ffe962f90b/figures/map.png" width="49%" alt="Melati-AudioSet-EAT-Large: mAP on AudioSet's evaluation set">
  <img src="https://huggingface.co/Scicom-intl/Who-Spoke-When-Over-the-Phone-Whisper-Large-V3-Merged/resolve/6b30eed0c28a4dc0003b8dc1f11ee95ed2637a4a/figures/results.png" width="49%" alt="Who-Spoke-When-Over-the-Phone-Whisper-Large-V3-Merged: DER on every test set">
  <img src="https://huggingface.co/Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3/resolve/618763b1ed3ae17cb9a2062d6d4d0de436828c7a/figures/fabench.png" width="49%" alt="Where-Words-Begin-and-End-Whisper-Large-V3: word-boundary error on FA-Bench's TIMIT core test">
</p>

And from elsewhere: [DBS-TIGER-DnR](https://huggingface.co/JusperLee/DBS-TIGER-DnR) separates speech from music and
effects where [PANNs Cnn14](https://zenodo.org/records/3987831) hears background (front), [Silero
VAD](https://github.com/snakers4/silero-vad) finds the pauses segments are cut in (seg),
[DNSMOS](https://github.com/microsoft/DNS-Challenge) scores quality beside SOTA-MOS, and
[MERaLiON-SER](https://huggingface.co/MERaLiON/MERaLiON-SER-v1) and
[emotion2vec+](https://huggingface.co/emotion2vec/emotion2vec_plus_large) are two of the seven emotion models. The
other five, Melati-Emotion-Heads, read [whisper-large-v3](https://huggingface.co/openai/whisper-large-v3),
Melati-Whisper-Large-V3, [w2v-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0),
[WavLM-large](https://huggingface.co/microsoft/wavlm-large) and emotion2vec+'s features; the non-verbal heads read
whisper-large-v3.

## The pipeline

Every GPU model sits behind its own server, and the pipeline is a client of them (`melati/pipeline.py`, driven by
`melati/run.py`). Emilia-Pipe runs the whole pipeline once per GPU worker, so every worker holds every model and each
model only ever sees one file's segments at a time; here each model is scaled on its own, by adding replicas or
raising a vLLM service's tensor-parallel size in `serve/cluster.json`, and dynamic batching fills every GPU call with
pieces of many recordings.

| stage | model (server) | Emilia-Pipe used |
|---|---|---|
| front: decode, one gain per recording, separation where needed | PANNs events + DBS-TIGER (`serve/front_server.py`) | UVR-MDX-Net on everything, peak normalisation |
| diar: who spoke when | Who-Spoke-When-Over-the-Phone (vLLM) | pyannote 3.1 |
| seg: single-speaker segments, cut only in pauses | Silero VAD (CPU) | Silero VAD on turns over 20 s, hard 30 s cuts |
| asr: transcription | [Melati-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Whisper-Large-V3), a merge of two whisper-large-v3 fine-tunes (vLLM) | Whisper medium (WhisperX) |
| align: word times | Where-Words-Begin-and-End (`serve/align_server.py`) | none |
| quality | SOTA-MOS at 24 kHz (its server) and DNSMOS (`serve/tag_server.py`), on mix and separated speech | DNSMOS at 16 kHz |
| tag: emotion | seven models averaged: our heads on five frozen encoders (`melati/ser.py`), MERaLiON-SER and emotion2vec+ (`serve/tag_server.py`) | none |
| tag: non-verbal | breaths: sound in the gaps between aligned words (`melati/nv_gaps.py`), labelled by our gap head on Whisper-large-v3 (`nv_whisper`); laughs and coughs, over speech too: our frame head on the same encoder (`melati/nv_frames.py`, `nvf_whisper`) | none |
| fill: fillers in voiced gaps | the ASR server, on each gap alone | none |
| conv: what a conversation needs beyond the segments | the speech no segment holds (turns under a second, the speech of an overlap), transcribed and aligned alone, and the gaps between segments searched by the two non-verbal heads (`melati/conversation.py`) | none: the overlap stays in both speakers' segments |
| export | FLAC 24 kHz + one manifest row per segment and one per stretch of conversation, nothing filtered | MP3 at 32 kbit/s, filtered |

```bash
python serve/launch.py up --config serve/cluster.json            # every model but the sound tagger
python serve/launch.py up --config serve/cluster_sounds.json     # the sound tagger, for the sounds stage
python -m melati.run --sources sources.jsonl --work work/ --out export/ \
    --endpoints $MELATI_DATA/serve/endpoints.json $MELATI_DATA/serve_sounds/endpoints.json
python -m melati.run --sources sources.jsonl --work work/ --out export/ --assemble
```

Without the second cluster the sounds stage is left out and the rows carry no sounds; any other stage whose service is
not up stops the run before it starts.

Every stage resumes by output existence and writes atomically, and every threshold lives in one export config, so a
subset is a query rather than a re-run.

**Two kinds of row.** A segment row is one speaker between two pauses. A conversation row is a stretch of the
recording as it ran, 20 to 120 s, with every speaker in it and the pauses between them: the segments' words and tags,
the turns too short to be a segment (`yeah`, `okay`), the words said while two speakers talk inside `<overlap>`,
`[pause]` where one speaker is silent for a second, and one line a turn opened by `<|speaker:N|>`. A stretch ends at a
pause over 3 s or at speech whose transcript does not fit it. On the 320 recordings of the published sample, run
again, that is 4,475 rows and 57.5 h, three in four with two speakers or more; with the overlapped speech left out,
as a segment row leaves it, only 2,120 rows remain (`results/conversations/sample.json`). `deploy/box_conv_sample.sh`
runs a set of recordings into shards of both, `deploy/box_conv_report.sh` checks and counts them
(`scripts/check_conversations.py` holds the conversation rows to the segments they name), and `scripts/conv_listen.py`
writes a page to check them by ear. The conversation rows are not in the published dataset yet.

## Getting started

Melati runs on Linux with NVIDIA GPUs. The scripts in `deploy/` were written for one shared machine with eight GPUs,
and each cluster config in `serve/` names the GPUs every server uses (`replicas`): edit those for your own.

**Settings.** `deploy/env.sh` reads them from the environment or from `$MELATI_ROOT/.env`, which also holds `HF_TOKEN`
and is never committed:

| variable | holds | default |
|---|---|---|
| `MELATI_ROOT` | the Python environments, third-party checkouts and `.env` | `/root/melati` |
| `MELATI_DATA` | data, models, results and the Hugging Face cache | `$MELATI_ROOT/data` |
| `MELATI_LOGS` | the logs of long runs | `$MELATI_ROOT/logs` |
| `PIP_MIRROR` | a PyPI mirror for the setup scripts | none |

Keep `MELATI_DATA` outside the clone. The Python code reads `MELATI_DATA` and `MELATI_ROOT` as well, and the cluster
configs write their paths as `${MELATI_DATA}/...`, which `serve/launch.py` fills in.

**Environments and public weights.** Each setup script builds one environment under `$MELATI_ROOT` and downloads what
it serves:

```bash
export MELATI_ROOT=/opt/melati MELATI_DATA=/data/melati
bash deploy/box_melati_setup.sh    # .venv-melati (stages, servers, tagging) and .venv-vllm (the ASR)
bash deploy/box_diar_setup.sh      # .venv-diar (the diarization model's vLLM)
bash deploy/box_align_setup.sh     # .venv-align (word times)
bash deploy/box_sed_setup.sh       # .venv-sed (the sound tagger)
$MELATI_ROOT/.venv-melati/bin/python -m pytest tests/
bash deploy/box_smoke.sh 0 0       # one recording through every stage, on GPU 0: a few minutes
```

**Released weights, in the pipeline's files.** The non-verbal gap and frame heads (`nv_whisper`, `nvf_whisper`) are
released together as [Melati-NonVerbal-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-NonVerbal-Whisper-Large-V3)
for `AutoModel`, while the pipeline reads each from its own file under `$MELATI_DATA/models`. `nonverbal/from_release.py`
writes those files from the release (`deploy/box_melati_setup.sh` runs it; with `--check` it compares them with the
release on a GPU). `deploy/box_nv_rel4.sh` and `deploy/box_nv_frames3.sh` train them again. The five emotion heads
are [Melati-Emotion-Heads](https://huggingface.co/Scicom-intl/Melati-Emotion-Heads), which `deploy/box_melati_setup.sh`
downloads into `$MELATI_DATA/models/ser_heads`; `deploy/box_emo_setup.sh`, then `deploy/box_emo_retrain.sh` train them
again (it downloads the corpora, about 28 GB). A cluster that serves only MERaLiON-SER and emotion2vec+ still tags
emotion, at the thresholds measured for that pair, which hold the seven models' precision for happy, angry and
surprised only. Every download is at the revision `melati/pins.py` names.

**What you train yourself.** One set of weights the pipeline reads is not on the Hub: the frame head behind the inline
sound tags (`serve/sounds_server.py`, `FRAMES_CKPT`), trained beside the AudioSet tagger's v3 by
`audioset/frames_train.py` (`deploy/box_audioset_frames.sh`), which needs AudioSet itself. Without it the sounds stage
still gives every segment its sounds (the `sounds` column) and writes no inline sound tags.

The setup and the smoke run were checked from a clean start on 2026-11-08, with no Hugging Face token: the four
environments, the tests, every service healthy, and a VoxConverse recording through all ten stages into 14 exported
rows. The scripts that trained the released models ran in order on one machine and have not been run again from a
clean start. To run your own recordings, list them (`python -m melati.sources --dir <audio> --list sources.jsonl`) and
run the commands above.

## Checks

`ruff check .` and `python -m pytest` need no GPU and no model weights, only
`pip install ruff==0.14.3 pytest numpy soundfile pyloudnorm pyarrow`; their settings are in `pyproject.toml`.

## The ASR model

`asr/` fine-tunes whisper-large-v3 with the recipe of
[How to Reduce Whisper Hallucination](https://arxiv.org/abs/2609.32560) (empty targets on voice-free audio, synthesised
hallucination phrases as positives) and adds Common Voice 22 as replay, because every fine-tune in that paper lost
multilingual accuracy. The released model, [Scicom-intl/Melati-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Whisper-Large-V3),
averages the weight changes of two of them (`asr/train/merge_models.py`) and is scored as vLLM serves it, with no
decoding constraint. See `asr/`, `deploy/box_asr_*.sh` and `deploy/box_hf_release.sh`.

## The tag classifiers

Every tag class is kept only where its precision was measured on labelled clips no model trained on, at a threshold
chosen on separate clips; the thresholds live in `melati/stage_export.py`.

- **Emotion** (`emotion/`): a small head (a learned mix of an encoder's layers, mean-pooled, one hidden layer) on
  each of Whisper-large-v3, Melati's Whisper fine-tune, w2v-BERT 2.0, WavLM-large and emotion2vec+'s features,
  trained on every openly downloadable EmoBox corpus plus CAMEO, Expresso and MELD; the seven models (these five, and
  MERaLiON-SER and emotion2vec+) are averaged. `emotion/fetch_corpora.py`, `build_manifest.py`, `extract.py`,
  `probe.py`, `ensemble.py`; MER2023 (gated) through `emotion/fetch_mer2023.py` and `deploy/box_emo_mer2023.sh`.
  The five heads are released for non-commercial research as
  [Scicom-intl/Melati-Emotion-Heads](https://huggingface.co/Scicom-intl/Melati-Emotion-Heads)
  (`deploy/box_emo_release_heads.sh`, card `emotion/heads_card.py`), and the Whisper head retrained on only the nine
  corpora whose licence explicitly allows a derivative (six languages) as
  [Scicom-intl/Melati-Emotion-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Emotion-Whisper-Large-V3)
  (`deploy/box_emo_release_head.sh`, `emotion/release.py`; helper `emotion/hf/melati_emotion.py`).
- **Non-verbal** (`nonverbal/`): two heads on the frozen Whisper-large-v3 encoder.
  - The **gap head** (the emotion heads' design, eleven outputs: speech, filler, breath, laugh, cough, sigh, sniff,
    throat clearing, sneeze, noise, other) labels the candidates `melati/nv_gaps.py` cuts out of each word gap, and
    tags **breaths**. It trains on PodcastFillers' CC BY episodes (events, and the gap candidates the pipeline's own
    rule finds, `nonverbal/candidates.py`), AMI's meetings (`nonverbal/ami.py`, CC BY 4.0: candidates labelled by the
    transcribers' marks, unmarked ones as `other`) and COUGHVID's and Coswara's coughs.
  - The **frame head** (`melati/nv_frames.py`, trained by `nonverbal/frames.py`) reads a whole segment and gives
    laughter, coughs, other vocal sounds and speech every 0.1 s; it tags **laughs** and **coughs**, including the ones
    over speech that no gap holds (most of AMI's). It trains on AMI's every frame and PodcastFillers' labelled regions.
  - Thresholds are chosen on PodcastFillers' validation episodes (`nonverbal/calib_pf.py`; coughs on AMI's dev
    meetings, as PodcastFillers labels none) and scored on its test episodes through the whole pipeline
    (`nonverbal/relabel.py`), on AMI's test meetings (`nonverbal/eval_ami.py`, `frames.py eval`) and, out of domain,
    on NonverbalTTS (`nonverbal/gap_rule.py`, `scripts/gap_curve.py`, `scripts/frames_diag.py`).
  - Released for non-commercial research as
    [Scicom-intl/Melati-NonVerbal-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-NonVerbal-Whisper-Large-V3):
    one checkpoint, the encoder and both heads, that `AutoModel` loads (`trust_remote_code`; `melati_hf/`), plus
    `melati_nonverbal.py` to tag a transcribed segment the way the pipeline does. Built and checked against the
    pipeline by `nonverbal/release.py`. NonverbalTTS's labels are CC BY-NC-SA 4.0, which cannot share one set of
    weights with PodcastFillers' licence, so it only scores the model; the first release trained on it and is replaced.
  - Rebuild: `deploy/box_nv_rel4.sh` (gap head), `box_nv_frames3.sh` (frame head), `box_nv_ship_rel4.sh` (into the
    pipeline, with the PodcastFillers and pilot re-runs).
- **Fillers**: written by the ASR model, or found when a voiced gap transcribed alone reads as one (Stage `fill`).

## What is wrong with Emilia-Pipe

`docs/emilia_bugs.md`: the defects of the upstream code, which ones the
[mesolitica fork](https://github.com/mesolitica/Emilia) fixed, and what each one does to the data, measured.

## Layout

| path | what |
|---|---|
| `melati/` | the pipeline stages and their shared code (`audio.py`, `tags.py`, `emotion.py`, `ser.py`, `nv_gaps.py`, `nonverbal.py`, `gaps.py`) |
| `asr/` | the Whisper fine-tune: corpus builders, mixes, training, merging, the release, the hallucination benchmark |
| `emotion/` | the emotion heads: corpus fetchers, manifest, features, training, the seven-model average, the labelling page |
| `nonverbal/` | the non-verbal heads: training clips (PodcastFillers, AMI, COUGHVID, Coswara), gap candidates, the gap and frame heads, their evaluations on NonverbalTTS, AMI and PodcastFillers |
| `serve/` | the model servers, the dynamic batcher, `launch.py` and the cluster config |
| `baselines/emilia_upstream/` | upstream Emilia-Pipe, unchanged, for the comparison |
| `scripts/` | experiments and audits that produce `results/`, indexed in `scripts/README.md` |
| `deploy/` | box scripts: environments, data fetches, runs; their settings in `deploy/env.sh`, the ones to start with in `deploy/README.md` |
| `results/` | aggregate JSON the paper reads |
| `preprint/` | the paper |
| `tests/` | `pytest tests/` |

## Licences

The code is Apache-2.0 (`LICENSE`). Code from elsewhere keeps its own licence, named in each file's header:
`baselines/emilia_upstream/` is Amphion's Emilia-Pipe (MIT, its `LICENSE` beside it), and `melati/third_party/dnsmos.py`
is Microsoft's DNSMOS (CC BY 4.0). The dataset is CC BY-NC 4.0, as its source, and each released model's card states
its own licence.

## Citation

```bibtex
@misc{zolkepli2026melati,
  title  = {Melati: Multilingual Expressive speech, Labelled for Affect, Tags and Interjections},
  author = {Husein Zolkepli},
  year   = {2026},
  note   = {Scicom (MSC) Berhad}
}
```
