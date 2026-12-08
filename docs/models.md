# The models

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

