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

## Round 3: tags two labellers agree on (`roundtrip/merge.py`, `results/roundtrip/score_round3.json`)

Two Whispers were trained on round 2's tags, each without half of the train recordings (`stt_train.py --hold-out
0/2` and `1/2`), and each labelled the half it never saw. `merge.py` keeps a tag where the pseudo-label and the
held-out Whisper put the same kind at the same place, adds one only the Whisper wrote for a kind it writes at 0.7
precision or more, and drops a kind it recalls under 0.15 of the time. Fear, surprise, disgust, sneezes, hums and
whispering went; pauses fell from 17 thousand to 3.9 thousand and coughs from 2.5 thousand to 476. The pipeline's
rate spans were replaced by whole-row tags from measurements (`prosody.py`): `<fast>` and `<slow>` for the fastest
and slowest 5% of a language's rows, `<loud>` and `<soft>` for a row 6 dB from its speaker's median level.

- **Cleaner labels did not make the TTS perform more.** On round 2's rows, for the seven kinds both rounds trained
  (laughs, breaths, happiness, anger, sniffs, gasps, throat clearing), the round trip returned 0.43 of the tags given
  at 0.68 precision, against round 2's 0.41 at 0.68.
- **Delivery tags are checked on the audio** (`delivery_check.py`), since Whisper's features are normalised to each
  clip's own maximum and never carry how loud it is. The same text in the same voice with and without the tag,
  median difference: `<fast>` +0.75 syllables a second (the tag's way in 74% of rows), `<slow>` -0.89 (83%),
  `<loud>` +2.3 dB (84%), `<soft>` -2.7 dB (82%), rows with no delivery tag -0.14 and +0.2
  (`results/roundtrip/delivery_round3.json`).

## Round 4: only the kinds with high agreement (`roundtrip/kappa.py`, `roundtrip/keep_kinds.py`)

`kappa.py` gives, per kind, Cohen's kappa between the pseudo-labels and the held-out Whisper over the 880,369 train
rows (`results/roundtrip/kappa_crossfold.json`). Round 4 trains only the kinds at 0.4 or more, and the four delivery
tags, which the audio check verifies instead. Recall / precision on the 1,900 round-trip rows; `plain` is how many
tags of the kind the Whisper writes when none was asked; `inserted` the share of 60 untagged rows given one tag where
it came back. The last two columns are the same rows spoken in voices that carry the kind (next section).

| kind | kappa | given | real | tagged | plain | tagged, carrying voice | plain | inserted |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: |
| laughs | 0.91 | 356 | 0.92 / 0.93 | 0.49 / 0.96 | 0 | 0.60 / 0.96 | 1 | 0.27 |
| breathes | 0.78 | 426 | 0.88 / 0.91 | 0.54 / 0.59 | 111 | 0.59 / 0.65 | 94 | 0.47 |
| happy | 0.69 | 590 | 0.93 / 0.92 | 0.49 / 0.75 | 121 | 0.62 / 0.75 | 172 | 0.15 |
| angry | 0.62 | 206 | 0.80 / 0.96 | 0.08 / 0.71 | 5 | 0.26 / 0.76 | 33 | 0.05 |
| sniffs | 0.61 | 192 | 0.80 / 0.96 | 0.52 / 0.91 | 1 | 0.74 / 0.93 | 3 | 0.43 |
| gasps | 0.47 | 94 | 0.66 / 0.87 | 0.04 / 1.00 | 0 | 0.07 / 0.78 | 0 | 0.00 |
| clears throat | 0.42 | 33 | 0.64 / 1.00 | 0.27 / 0.90 | 0 | 0.42 / 0.93 | 0 | 0.23 |
| all seven | | 1,897 | 0.87 / 0.93 | 0.43 / 0.74 | 238 | 0.55 / 0.78 | 303 | 0.23 |

Dropped under the floor: pauses 0.32, crying 0.34, sighs 0.30, shouting 0.30, groans 0.28, sadness 0.28, screams
0.25, coughs 0.21.

- **The Whisper hears the kept kinds in real speech**: 0.87 recall at 0.93 precision, and 9 of 200 untagged rows
  given a tag.
- **Restricting the kinds raised precision, not recall.** On round 2's rows and these seven kinds, each TTS judged by
  each round's Whisper (`score_round3_stt4.json`, `score_round4_stt3.json`):

  | TTS | judged by round 3's Whisper | by round 4's |
  | --- | --- | --- |
  | round 3 | 0.427 / 0.682 | 0.421 / 0.676 |
  | round 4 | 0.427 / 0.726 | 0.422 / 0.725 |

  The two judges agree to 0.006, so the judge is not what limits the score. The TTS returns the same share of the
  tags and writes fewer unasked ones; its words are also clearer (CER 0.151 to 0.111).
- **Delivery** (`delivery_round4.json`): `<fast>` +0.60 syllables a second (70% of rows), `<slow>` -0.84 (83%),
  `<loud>` +2.5 dB (84%), `<soft>` -3.1 dB (87%), no delivery tag -0.02 and +0.1.

## The voice decides whether a tag is performed (`roundtrip/by_voice.py`, `roundtrip/voices.py`)

Two rounds of label cleaning moved the round trip's recall on the seven shared kinds from 0.41 to 0.43. The voice
the row is spoken in moves it by 0.07 to 0.12.

The TTS is given a speaker's name beside the text. `split.py` picks, for the round trip, the 16 train speakers with
the most clean speech, and those speakers seldom carry the tags: none of the 16 laughs, or is tagged happy or angry,
as often as the average train row (`by_voice_round4.json`). `by_voice.py` measures how far a tag belongs to its
speaker: for a row holding a kind, the share of the same speaker's other rows that hold it, over the share of all
rows that do.

| kind | train rows | share of rows | of the same speaker's other rows | lift |
| --- | ---: | ---: | ---: | ---: |
| happy | 162,204 | 18.4% | 33.4% | 1.8 |
| laughs | 35,047 | 4.0% | 9.6% | 2.4 |
| breathes | 54,154 | 6.2% | 25.7% | 4.2 |
| angry | 42,970 | 4.9% | 25.6% | 5.2 |
| gasps | 1,035 | 0.12% | 0.79% | 6.7 |
| sniffs | 637 | 0.07% | 0.79% | 10.9 |
| clears throat | 100 | 0.01% | 0.32% | 27.8 |

In round 2's wider tags the rare kinds are a few speakers' own: sadness 17 times, hums 40, shouting 69, screams 87.
14% of the angry rows and 21% of the happy rows come from speakers tagged so on over half their other rows.

`voices.py` writes the same round-trip rows with, for each tagged row, a voice drawn from the eight train speakers
who hold the row's rarest kind most often (200 rows or more, median SOTA-MOS 3.0 or more, the kind on at most 60% of
their rows). The same rows with no tag, in the same voices, are the control. Recall of the round trip over every kind
a round trained, the 16 clean voices against the carrying voices, each round's own TTS and Whisper:

| round | kinds | given | 16 clean voices | carrying voices | CER, clean | CER, carrying |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| 2 | 22 | 4,499 | 0.267 / 0.637 | 0.335 / 0.656 | 0.140 | 0.092 |
| 3 | 16 | 3,409 | 0.360 / 0.715 | 0.463 / 0.739 | 0.138 | 0.104 |
| 4 | 7 | 1,897 | 0.434 / 0.745 | 0.552 / 0.781 | 0.132 | 0.101 |

- **Anger was the clearest case**: 0.08 to 0.09 in the clean voices in every round, 0.26 to 0.31 in voices that
  carry it. In those voices it comes back on 30% of the rows given it and on 9% of the same rows spoken with no tag,
  so most of the gain is the tag and part is the voice's own.
- **Rare sounds follow**: sniffs 0.52 to 0.74 (round 4), throat clearing 0.27 to 0.42; in round 3, coughs 0.13 to
  0.22, crying 0.10 to 0.19, sadness 0.10 to 0.22.
- **Delivery doubles**: `<loud>` +2.5 dB to +4.8 dB (90% of rows), `<soft>` -3.1 to -5.7 dB (91%), `<fast>` +0.60
  to +0.91 syllables a second (`delivery_round4_voiced.json`).
- **A carrying voice does not rescue a kind the Whisper cannot hear in real speech**: in round 2, fear (0.04 to
  0.05), surprise (0.09 to 0.06), disgust and sadness stay where they were. So the two failures separate. A kind
  unheard in real audio has labels that do not follow the audio. A kind heard in real audio and not returned by the
  round trip is one the TTS learnt as part of some voices, and it needs voices that carry it, at test and in
  training.
- Gasps stay under 0.1 in any voice (heard at 0.66 in real speech): 1,035 training rows are not enough for the TTS.
