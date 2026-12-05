# The round trip: do Melati's tags survive speech?

A test of the dataset as a whole. A TTS fine-tuned on Melati speaks text that carries Melati's tags; a Whisper
fine-tuned on Melati transcribes that speech; the tags it writes are compared with the tags it was given. If the tags
in the rows are consistent with their audio, a TTS learns to perform them and an STT learns to hear them, and the
round trip returns them. If they are noise, neither model can learn them and the round trip returns nothing.

| step | script | where it runs |
| --- | --- | --- |
| train and test splits, by recording, every tag kind in test | `split.py` | CPU |
| every row as 16 kHz int16, for random access | `pcm.py` | CPU |
| NeuCodec speech tokens for the train rows | `encode.py` | GPUs (`.venv-codec`) |
| the TTS training blocks | `pack.py` | CPU |
| fine-tune Scicom-intl/Multilingual-Expressive-TTS-1.7B | `tts_train.py` | 8 GPUs (`.venv-rt`) |
| fine-tune openai/whisper-large-v3 on `tagged_text` | `stt_train.py` | 8 GPUs (`.venv-rt`) |
| speak the test rows | `tts_generate.py`, `decode.py` | GPUs (`.venv-vllm`, `.venv-codec`) |
| transcribe and score the tags | `stt_eval.py` | GPUs (`.venv-rt`) |

`deploy/box_rt_setup.sh` builds the two environments.

## The test

- **Split.** A recording is in one split only, so no speaker is in both. The rarest kinds (whispering, throat
  clearing, coughs, sniffs, sadness) decide first: their recordings alternate between the splits until test holds a
  quarter of each kind. Random recordings fill test to 1% of the hours (it ends larger, since those recordings are
  long). The round-trip rows are up to 200 test rows of 2 to 20 s holding each kind, and 200 holding none.
- **Voices.** The TTS speaks every round-trip row in one of the 16 train speakers with the most clean speech
  (SOTA-MOS 3.5 or more), as `melati_<speaker>`, so the voice is one it learned and the text is one it never saw.
- **Conditions.**
  - `real`: the STT on the round-trip rows' own recorded audio, against Melati's tags. Can it hear the tags at all?
  - `gen:ft_tagged`: the fine-tuned TTS given the tagged text. The round trip.
  - `gen:ft_plain`: the fine-tuned TTS given the same text with every tag removed. A control: tags the STT writes here
    were not asked for.
  - `gen:base_tagged`: the released TTS, never trained on these tags, given the tagged text. A control: what the
    tags do to a model that never learned them.
- **Scores.** Per tag kind, counted within each utterance as a multiset (a scope once, by its name): recall (of the
  tags given, how many came back) and precision (of the tags written, how many were given). Word CER and WER with
  every tag removed, so the tags cannot buy a better transcript.

## Results (`results/roundtrip/score_ft.json`)

Two epochs each: the TTS 2,050 steps of 10,240-token blocks (loss 6.26 to 5.85), Whisper 6,878 steps of 256 clips.
Recall / precision per tag kind, then the tags written. `real` is the fine-tuned Whisper on the rows' own recordings;
the other three are the 1,741 round-trip rows spoken by a TTS and transcribed by it.

| kind | given | real | ft_tagged | base_tagged | written: ft_tagged | written: ft_plain |
| --- | ---: | --- | --- | --- | ---: | ---: |
| laughs | 283 | 0.88 / 0.92 | 0.47 / 0.96 | 0.45 / 0.68 | 138 | 3 |
| breathes | 499 | 0.75 / 0.81 | 0.47 / 0.54 | 0.46 / 0.31 | 436 | 121 |
| happy | 418 | 0.70 / 0.85 | 0.41 / 0.67 | 0.14 / 0.63 | 255 | 83 |
| angry | 210 | 0.54 / 0.92 | 0.08 / 0.64 | 0.03 / 0.40 | 25 | 13 |
| sniffs | 213 | 0.36 / 1.00 | 0.07 / 0.71 | 0.02 / 0.44 | 21 | 1 |
| clears throat | 36 | 0.36 / 0.93 | 0.00 / 0.00 | 0.00 / 0.00 | 1 | 0 |
| coughs | 62 | 0.16 / 0.83 | 0.03 / 1.00 | 0.06 / 0.67 | 2 | 0 |
| surprised | 200 | 0.09 / 1.00 | 0.09 / 0.61 | 0.01 / 0.14 | 28 | 15 |
| fearful | 207 | 0.08 / 0.76 | 0.01 / 0.23 | 0.00 / - | 13 | 2 |
| sad | 181 | 0.03 / 0.71 | 0.01 / 0.33 | 0.00 / - | 3 | 3 |
| whisper | 10 | 0.00 / - | 0.00 / - | 0.00 / - | 0 | 0 |
| all | 2,319 | 0.50 / 0.86 | 0.25 / 0.64 | 0.19 / 0.41 | 922 | 241 |

- **The STT hears the tags in real speech** where they are frequent: laughs, breaths and happiness at 0.70 to 0.88
  recall and 0.81 to 0.92 precision; on 2,000 test rows at random, 0.67 / 0.81 overall. It rarely writes the rare
  kinds, but when it does it is mostly right (precision 0.71 to 1.00).
- **The fine-tuned TTS performs what it is asked**: given `[laughs]` it laughs where the STT hears it 47% of the time,
  and 132 of the 138 laughs the STT writes were asked for; the same text without tags yields 3 laughs. Happiness:
  255 written against 83 without tags. Breaths are part of speech either way (121 with no tag asked).
- **Against the released model** (`base_tagged`, which already knew `[laughs]` and `[breathes]`), fine-tuning lifts
  happiness from 0.14 to 0.41 recall and every kind's precision (all tags 0.41 to 0.64).
- **What does not survive**: sadness, fear, surprise, throat clearing, coughs and whispering, which the STT barely
  hears even in the real recordings. The round trip cannot check a kind the STT cannot hear.
- Word CER (tags removed): real 0.037, ft_tagged 0.104, ft_plain 0.120, base_tagged 0.086.
- **Large-v3's generation config suppresses 88 symbol tokens, `[` and `<` among them**: decoded with it, the
  fine-tuned Whisper wrote no tag at all. `stt_train.py` and `stt_eval.py` clear the list.

## Round 2: wider candidates (`roundtrip/candidates.json`, `results/roundtrip/score_round2.json`)

Every row's tags drawn again from the signals the pipeline stored (`roundtrip/scan.py`, `roundtrip/candidates.py`):
23 kinds instead of 11, thresholds about twice as loose, the same split and audio; both trainings show a kind with
under 3,000 tags up to 8 times. On the 2,672 round-trip rows, per kind: how often the STT writes the kind on a row
given it, on the recorded audio (`real`), on the TTS given the tags (`tagged`) and on the TTS given the same text
without them (`plain`); and on 60 untagged rows given one tag of the kind at a random place (`inserted`).

| kind | rows | real | tagged | plain | inserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| laughs | 409 | 0.92 | 0.57 | 0.00 | 0.28 |
| breathes | 553 | 0.77 | 0.54 | 0.11 | 0.17 |
| happy | 847 | 0.80 | 0.49 | 0.14 | 0.10 |
| sniffs | 205 | 0.76 | 0.36 | 0.01 | 0.12 |
| clears throat | 53 | 0.66 | 0.25 | 0.00 | 0.05 |
| pause | 218 | 0.40 | 0.12 | 0.02 | 0.07 |
| angry | 220 | 0.50 | 0.09 | 0.02 | 0.07 |
| gasps | 150 | 0.52 | 0.03 | 0.00 | 0.00 |
| coughs | 195 | 0.43 | 0.05 | 0.00 | 0.00 |
| sneezes | 52 | 0.29 | 0.02 | 0.00 | 0.00 |
| sighs | 24 | 0.25 | 0.08 | 0.04 | 0.02 |
| cries | 83 | 0.23 | 0.02 | 0.00 | 0.00 |
| surprised | 203 | 0.11 | 0.09 | 0.03 | 0.02 |
| fearful | 231 | 0.13 | 0.04 | 0.02 | 0.02 |
| sad | 211 | 0.08 | 0.02 | 0.01 | 0.00 |
| disgusted | 194 | 0.07 | 0.00 | 0.00 | 0.00 |
| slow / fast | 211 / 37 | 0.03 / 0.00 | 0.03 / 0.00 | 0.01 / 0.00 | 0.00 |

Whispering, shouting, screams, groans and hums have under 15 test rows each and are not heard in any condition.

- **Three groups.** Both directions work: laughs, breaths, happiness, sniffs, throat clearing (and partly pauses,
  anger). The STT hears it but the TTS rarely performs it: gasps, coughs, sneezes, sighs, crying, which hold 250 to
  2,200 training tags each. Neither: sadness, fear, surprise, disgust and the rate spans; their labels do not follow
  the audio closely enough to be learnt from 4,000 to 13,000 examples.
- **Oversampling helped the STT** on the rare sounds it already had: on real audio sniffs 0.36 to 0.72 recall
  (precision 1.00 to 0.88), coughs 0.16 to 0.43, throat clearing 0.36 to 0.66, at about the same precision for the
  common kinds (all tags: 0.52 recall, 0.82 precision over 4,499 tags).
- **A tag placed at random is followed half as often as one where it was heard** (laughs 0.28 against 0.57): the TTS
  learnt the tags with their contexts, so it performs them best where a speaker would.
