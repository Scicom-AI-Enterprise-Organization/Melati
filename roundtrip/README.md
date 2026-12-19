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

## Round 5: films and cartoons, and documents that name no speaker (`roundtrip/join.py`, `pack.py --no-voice`)

Two changes. The podcast rows of round 3 were joined with 165,514 rows from Malay films and cartoons (164 h, run
through the same pipeline, their candidate tags merged with a held-out Whisper's as in round 3): train 1,036,603
rows, 1,680 h. And a fifth of the TTS's training documents name no speaker (`<|im_start|>melati: ...`), so that the
text and its tags are all that decide the delivery there; `tts_generate.py --voice melati` asks for it. The TTS
trained 3 epochs from the released model, the Whisper one epoch from round 3's.

The films and cartoons were merged by round 3's rule, not round 4's floor. On them the held-out Whisper (podcasts
only) agrees with the candidates at kappa 0.87 for laughs, 0.68 breaths, 0.67 happy, 0.65 angry and 0.50 for
sadness (podcasts 0.28); crying 0.26, sighs 0.29, shouting 0.24 and coughs 0.17 stay low
(`results/expressive/kappa_h0.json`), so a floor of 0.4 would have added sadness alone.

Recall / precision on round 5's 2,499 round-trip rows, judged by round 5's Whisper (`score_round5.json`). The three
generated columns are the same rows in the 16 clean voices, in voices that carry each row's rarest kind, and with
no speaker named; the last column counts the tags written when the no-speaker rows are spoken with no tag.

| kind | given | real | clean voices | carrying voices | no speaker named | plain, no speaker |
| --- | ---: | --- | --- | --- | --- | ---: |
| happy | 761 | 0.90 / 0.91 | 0.52 / 0.77 | 0.63 / 0.71 | 0.68 / 0.78 | 267 |
| breathes | 540 | 0.88 / 0.88 | 0.52 / 0.59 | 0.58 / 0.64 | 0.70 / 0.71 | 67 |
| laughs | 399 | 0.93 / 0.91 | 0.60 / 0.92 | 0.63 / 0.91 | 0.58 / 0.92 | 5 |
| angry | 225 | 0.81 / 0.96 | 0.11 / 0.69 | 0.30 / 0.69 | 0.43 / 0.82 | 45 |
| pause | 202 | 0.40 / 0.89 | 0.14 / 0.62 | 0.09 / 0.59 | 0.14 / 0.61 | 7 |
| sad | 200 | 0.56 / 0.96 | 0.07 / 0.82 | 0.12 / 0.92 | 0.41 / 0.99 | 4 |
| sniffs | 196 | 0.78 / 0.99 | 0.46 / 0.83 | 0.62 / 0.92 | 0.57 / 0.97 | 2 |
| gasps | 108 | 0.69 / 0.88 | 0.06 / 0.64 | 0.06 / 0.67 | 0.10 / 0.85 | 2 |
| coughs | 97 | 0.55 / 0.95 | 0.12 / 0.92 | 0.19 / 0.75 | 0.20 / 0.83 | 0 |
| surprised | 51 | 0.90 / 1.00 | 0.29 / 0.94 | 0.53 / 1.00 | 0.57 / 0.94 | 5 |
| clears throat | 33 | 0.79 / 0.87 | 0.33 / 0.85 | 0.39 / 0.57 | 0.24 / 0.62 | 1 |
| cries | 30 | 0.57 / 0.85 | 0.07 / 1.00 | 0.07 / 0.29 | 0.10 / 0.60 | 0 |
| disgusted | 18 | 0.83 / 0.94 | 0.00 / 0.00 | 0.06 / 1.00 | 0.28 / 1.00 | 0 |
| fearful | 13 | 0.62 / 0.89 | 0.08 / 1.00 | 0.23 / 0.75 | 0.00 / 0.00 | 3 |
| sighs | 13 | 0.85 / 0.92 | 0.31 / 0.57 | 0.69 / 0.75 | 0.62 / 1.00 | 4 |
| all but delivery | 2,889 | 0.80 / 0.91 | 0.39 / 0.74 | 0.47 / 0.74 | 0.53 / 0.80 | 412 |

- **Naming no speaker returns more tags than any named voice.** On round 4's rows and seven kinds, judged by round
  4's Whisper (`score_round5_stt4.json`): round 4's TTS 0.43 / 0.74 in the clean voices and 0.55 / 0.78 in carrying
  voices, round 5's TTS with no speaker 0.61 / 0.81. On round 3's rows and 16 kinds, judged by round 3's Whisper
  (`score_round5_stt3.json`): 0.36 / 0.72, 0.46 / 0.74, and 0.53 / 0.78.
- **In a named voice round 5's TTS is round 3's.** On round 3's rows it returns 0.38 / 0.73 in the clean voices
  (round 3: 0.36 / 0.72) and 0.46 / 0.74 in carrying voices (0.46 / 0.74). So the new sources and the unnamed
  documents did not change what a named voice does; the gain is in leaving the voice to the model.
- **The emotions gain most**: anger 0.08 (round 4, clean) and 0.26 (carrying) to 0.48 at 0.88 precision; sadness on
  round 3's rows 0.10 and 0.22 to 0.41 at 0.95; `<soft>` 0.12 and 0.26 to 0.42. Breaths 0.54 to 0.72, happiness
  0.49 to 0.70. Laughs do as well in a carrying voice (0.60) and sniffs better (0.74 against 0.55).
- **Still not performed in any condition**: gasps (0.10), pauses (0.14), crying (0.10), and coughs (0.20). Each is
  recognised in recorded audio (0.40 to 0.69), so the TTS is what fails.
- **A tag put on text that had none** (`ins_tagged`, 60 rows a kind, 22 kinds) returns on 0.11 of rows in the clean
  voices and 0.16 with no speaker, at 0.23 and 0.28 precision. Sniffs (0.43), breaths (0.62) and happiness (0.48)
  lead; the precision is low because breaths and happiness are also written unasked.
- **Delivery** (`delivery_round5*.json`), tagged minus plain, median: clean voices `<fast>` +0.72 syllables a second
  (73% of rows), `<slow>` -0.99 (84%), `<loud>` +2.5 dB (85%), `<soft>` -3.2 dB (86%); carrying voices +0.89, -0.90,
  +5.1 dB (88%), -4.9 dB (93%); no speaker +0.93 (76%), -1.01 (84%), +4.0 dB (84%), -8.8 dB (92%). Rows with no
  delivery tag move by -0.2 syllables a second and under 0.4 dB.
- **What the real column is worth here**: the test rows' tags were merged with a held-out Whisper's labels like the
  train rows', so `real` for sadness, surprise, disgust and fear (0.56 to 0.90) is agreement between two Whispers
  on tags one of them confirmed, and is an upper reading.
- With no speaker named the model chooses the voice, and it is free to choose one that fits the tag. That shows the
  tags were learnt; it is not yet control of a tag in a voice the user chose.

## Round 6: a vote of three labellers (`roundtrip/vote.py`, `results/expressive/kappa_h0_h1.json`)

The second cross-fold Whisper labelled the films and cartoons too, so every one of their 165,514 rows has three
labellers: the candidates and two Whispers, each trained on half the podcasts and on none of this source. Cohen's
kappa over rows, for each pair, and the rows where both Whispers write the kind:

| kind | candidates and Whisper A | candidates and Whisper B | the two Whispers | rows both write |
| --- | ---: | ---: | ---: | ---: |
| laughs | 0.87 | 0.87 | 0.93 | 5,809 |
| breathes | 0.68 | 0.69 | 0.86 | 9,306 |
| happy | 0.67 | 0.68 | 0.86 | 45,066 |
| angry | 0.65 | 0.66 | 0.85 | 18,812 |
| sad | 0.50 | 0.46 | 0.72 | 3,350 |
| surprised | 0.37 | 0.39 | 0.70 | 2,253 |
| gasps | 0.28 | 0.29 | 0.69 | 806 |
| pause | 0.35 | 0.35 | 0.65 | 1,358 |
| cries | 0.26 | 0.27 | 0.60 | 384 |
| fearful | 0.26 | 0.28 | 0.59 | 1,026 |
| disgusted | 0.22 | 0.21 | 0.57 | 447 |
| sighs | 0.29 | 0.30 | 0.58 | 187 |
| screams | 0.05 | 0.04 | 0.50 | 112 |
| shout | 0.24 | 0.21 | 0.48 | 125 |
| coughs | 0.17 | 0.18 | 0.46 | 245 |
| groans | 0.32 | 0.25 | 0.44 | 66 |

The two Whispers agree with each other far more than either agrees with the candidates: sadness 0.72 against 0.50,
surprise 0.70 against 0.37, gasps 0.69 against 0.28, crying 0.60 against 0.26, screams 0.50 against 0.05. Both were
trained on the candidates' recipe on podcasts, so they share what that recipe taught them; what the number says is
that a model's reading of the audio is steadier across the films than the thresholds the candidates are drawn at.
`vote.py` therefore makes the pseudo-label one voter of three: a tag stays where two of the three put the same kind
at the same place, for every kind some pair agrees on at kappa 0.4 or more. A sound both Whispers write where the
thresholds missed it is kept, and a candidate neither writes is dropped. The podcast rows have one held-out Whisper
each and keep round 3's tags.

What the vote changed on the films and cartoons (`results/expressive/vote.json`; round 5's merge of the same rows in
brackets): sad 2,497 (1,350), surprised 2,224 (1,186), pause 1,651 (856), fearful 987 (370), gasps 745 (204),
disgusted 453 (133), cries 397 (125), coughs 248 (0), sighs 180 (47), shout 85 (33), screams 71 (0). Of the kept
gasps 507 of 745 were written by the two Whispers alone, of the cries 229 of 397, of the fear 507 of 987, of the
screams 63 of 71; of the laughs 579 of 5,698. Hums, sneezes and whispering have no pair at 0.4 and are dropped. The
join with round 3's podcast rows has the same split as round 5; `pick.py` took 2,617 round-trip rows and
`pack.py` wrote 1,125,872 documents, 225,690 naming no speaker (`round6_{join,pick,pack}.json`). Both models were
trained as in round 5: the TTS 3 epochs from the released model, the Whisper one epoch from round 3's.

Recall / precision on round 6's 2,617 round-trip rows, judged by round 6's Whisper (`score_round6.json`), columns as
in round 5:

| kind | given | real | clean voices | carrying voices | no speaker named | plain, no speaker |
| --- | ---: | --- | --- | --- | --- | ---: |
| happy | 825 | 0.91 / 0.92 | 0.52 / 0.79 | 0.67 / 0.73 | 0.71 / 0.78 | 291 |
| breathes | 590 | 0.87 / 0.91 | 0.53 / 0.57 | 0.62 / 0.65 | 0.72 / 0.68 | 76 |
| laughs | 432 | 0.91 / 0.94 | 0.57 / 0.89 | 0.69 / 0.90 | 0.60 / 0.93 | 8 |
| angry | 230 | 0.84 / 0.96 | 0.10 / 0.67 | 0.37 / 0.66 | 0.47 / 0.75 | 49 |
| pause | 205 | 0.52 / 0.88 | 0.11 / 0.52 | 0.13 / 0.47 | 0.13 / 0.47 | 4 |
| sad | 202 | 0.71 / 0.92 | 0.08 / 0.76 | 0.16 / 0.92 | 0.41 / 0.92 | 6 |
| sniffs | 200 | 0.83 / 0.99 | 0.55 / 0.87 | 0.62 / 0.89 | 0.58 / 0.91 | 4 |
| gasps | 156 | 0.70 / 0.89 | 0.04 / 0.75 | 0.06 / 0.83 | 0.08 / 0.60 | 0 |
| coughs | 118 | 0.62 / 0.92 | 0.14 / 0.81 | 0.26 / 0.84 | 0.12 / 0.64 | 1 |
| surprised | 66 | 0.80 / 1.00 | 0.29 / 0.90 | 0.44 / 0.94 | 0.45 / 0.83 | 10 |
| cries | 39 | 0.64 / 0.83 | 0.13 / 0.71 | 0.05 / 0.67 | 0.19 / 0.58 | 0 |
| fearful | 39 | 0.72 / 0.80 | 0.05 / 0.50 | 0.23 / 0.75 | 0.10 / 0.27 | 3 |
| clears throat | 34 | 0.74 / 0.81 | 0.26 / 0.60 | 0.35 / 0.71 | 0.21 / 0.88 | 1 |
| sighs | 27 | 0.85 / 1.00 | 0.22 / 0.60 | 0.56 / 1.00 | 0.41 / 0.73 | 4 |
| disgusted | 24 | 0.75 / 0.90 | 0.00 / 0.00 | 0.04 / 1.00 | 0.54 / 0.87 | 0 |
| all but delivery | 3,195 | 0.82 / 0.92 | 0.38 / 0.73 | 0.50 / 0.74 | 0.53 / 0.76 | 458 |

Round 5's rows spoken with no speaker named, so that only the training labels differ between the first two columns
(`score_round5.json`, `score_round6_stt5.json`, `score_round6.json`):

| kind | given | round 5's TTS, round 5's Whisper | round 6's TTS, round 5's Whisper | round 6's TTS, round 6's Whisper |
| --- | ---: | --- | --- | --- |
| happy | 761 | 0.68 / 0.78 | 0.71 / 0.78 | 0.70 / 0.79 |
| breathes | 540 | 0.70 / 0.71 | 0.71 / 0.68 | 0.72 / 0.69 |
| laughs | 399 | 0.58 / 0.92 | 0.61 / 0.93 | 0.60 / 0.94 |
| angry | 225 | 0.43 / 0.82 | 0.48 / 0.79 | 0.47 / 0.80 |
| pause | 202 | 0.14 / 0.61 | 0.12 / 0.67 | 0.11 / 0.52 |
| sad | 200 | 0.41 / 0.99 | 0.30 / 0.98 | 0.41 / 0.94 |
| sniffs | 196 | 0.57 / 0.97 | 0.59 / 0.94 | 0.59 / 0.92 |
| gasps | 108 | 0.10 / 0.85 | 0.05 / 1.00 | 0.08 / 0.90 |
| coughs | 97 | 0.20 / 0.83 | 0.10 / 0.83 | 0.12 / 0.75 |
| surprised | 51 | 0.57 / 0.94 | 0.45 / 0.88 | 0.61 / 0.86 |
| clears throat | 33 | 0.24 / 0.62 | 0.27 / 0.82 | 0.21 / 0.88 |
| cries | 30 | 0.10 / 0.60 | 0.13 / 0.67 | 0.17 / 0.62 |
| disgusted | 18 | 0.28 / 1.00 | 0.28 / 0.83 | 0.61 / 0.85 |
| fearful | 13 | 0.00 / 0.00 | 0.15 / 0.50 | 0.15 / 0.17 |
| sighs | 13 | 0.62 / 1.00 | 0.46 / 0.55 | 0.38 / 0.45 |
| all but delivery | 2,889 | 0.53 / 0.80 | 0.53 / 0.78 | 0.54 / 0.78 |

- **The vote did not change what the TTS performs.** On round 5's rows under round 5's Whisper round 6's TTS returns
  0.38 / 0.72 in the clean voices (round 5's TTS 0.39 / 0.74), 0.47 / 0.75 in carrying voices (0.47 / 0.74) and
  0.53 / 0.78 with no speaker (0.53 / 0.80). On round 4's rows and seven kinds under round 4's Whisper, no speaker:
  0.61 / 0.82 against 0.61 / 0.81 (`score_round6_stt4.json`). The films and cartoons give two to four times the
  labels of gasps, crying, fear and pauses, and coughs where the merge kept none, and these are still performed in
  0.08 to 0.19 of the rows that ask for them.
- **The vote did change the Whisper.** Recorded audio, round 5's rows and round 5's tags: round 5's Whisper 0.80 /
  0.91, round 6's 0.81 / 0.90 (`score_round5_stt6.json`), with sadness 0.56 to 0.66, pauses 0.40 to 0.49 and sniffs
  0.78 to 0.83, judged against round 5's tags. On round 6's rows round 5's Whisper returns
  0.77 / 0.92 and round 6's 0.82 / 0.92: gasps 0.51 to 0.70, coughs 0.48 to 0.62, crying 0.49 to 0.64, sadness 0.56
  to 0.71, fear 0.33 to 0.72 (39 rows). Those rows' tags come from the vote, in which two Whispers of the same recipe
  hold two of three votes, so the second pair of numbers is agreement with a rule the model was trained on.
- **The judge moves a kind by as much as a round does.** Round 6's TTS on round 5's sad rows is 0.30 by round 5's
  Whisper and 0.41 by round 6's; surprise 0.45 and 0.61; disgust 0.28 and 0.61 (18 rows). Compare rounds under one
  Whisper, and read a difference of 0.1 on a kind with under 200 rows as noise.
- **Inserted tags** (60 rows a kind, 22 kinds, each round's Whisper): 0.11 / 0.28 in the clean voices and 0.16 /
  0.29 with no speaker, against round 5's 0.11 / 0.23 and 0.16 / 0.28.
- **Delivery** (`delivery_round6*.json`), tagged minus plain, median: clean voices `<fast>` +0.95 syllables a second
  (78% of rows), `<slow>` -0.92 (79%), `<loud>` +2.4 dB (83%), `<soft>` -3.0 dB (86%); carrying voices +0.90, -0.92,
  +4.6 dB (91%), -5.4 dB (91%); no speaker +1.05 (78%), -1.23 (87%), +3.9 dB (84%), -9.7 dB (94%).
- **So the labels are no longer what limits the round trip.** Three rounds of cleaner or more labels (the merge, the
  floor, the vote) each left the TTS where it was, and each change of how the voice is given (clean, carrying, none)
  moved it. The sounds that fail are short events between words; the kinds that work colour whole phrases. What is
  left to try is on the TTS side: more showings of the short events, or a loss that weighs the frames where they
  happen.

## An outside judge of the generated sounds (`roundtrip/sound_check.py`, `results/roundtrip/sounds_round6.json`)

The Whisper that scores a round was trained on the same tags as the TTS it scores, so the two could agree on a
sound that is no laugh. The sounds stage's frame taggers (BEATs, ATST-F and M2D trained on AudioSet's timed events,
their mean) never saw either model's training rows. `sound_check.py` gives every clip the highest probability of
each kind's AudioSet classes over its frames, for the recorded row, the generated tagged clip and the generated
plain clip, and asks three things of each kind: how often the tagged clip is above the plain one, how well the
probability separates rows that ask for the kind from rows that do not (AUC), and how many clips pass the
threshold the dataset's own export uses.

Round 6's TTS on round 6's rows, clean voices (carrying voices and no speaker are in the file):

| kind | rows asking | tagged above plain | AUC, generated | AUC, recorded | median, generated | median, recorded |
|---|---|---|---|---|---|---|
| laughs | 367 | 97% | 0.95 | 0.99 | 0.36 | 0.53 |
| breathes | 440 | 81% | 0.86 | 0.85 | 0.75 | 0.63 |
| sniffs | 197 | 96% | 0.93 | 1.00 | 0.14 | 0.25 |
| sighs | 26 | 92% | 0.93 | 1.00 | 0.08 | 0.17 |
| gasps | 155 | 92% | 0.88 | 0.94 | 0.06 | 0.17 |
| clears throat | 34 | 91% | 0.82 | 1.00 | 0.03 | 0.25 |
| cries | 34 | 100% | 0.88 | 0.97 | 0.01 | 0.25 |
| coughs | 115 | 79% | 0.78 | 0.99 | 0.01 | 0.42 |

- **Every tag changes the audio in its own direction.** The tagged clip is above the plain one in 79% to 100% of
  rows for every kind, and the taggers tell asked rows from unasked ones at an AUC of 0.78 to 0.95 in generated audio.
  So the TTS reads every one of these tags, the ones Whisper returns in a tenth of the rows included.
- **What it makes is a faint version of the sound.** The median probability of a generated cough is 0.01 against
  0.42 for a recorded one, crying 0.01 against 0.25, throat clearing 0.03 against 0.25, a gasp 0.06 against 0.17.
  Laughs (0.36 against 0.53), sniffs and breaths are close to the recordings. At the export's thresholds laughs
  pass in 54% of generated clips (recorded 80%), sniffs 48% (93%), coughs 8% (36%), throat clearing 6% (82%).
- **So the short events fail by strength, which is what guidance and a weighted loss act on.**

## Guidance at generation (`roundtrip/tts_guided.py`, `results/roundtrip/score_round6_guided.json`)

The TTS is asked for every step twice, once with the tagged text and once with the same words and voice without
the tags, and samples from `log p(plain) + scale * (log p(tagged) - log p(plain))`. Scale 1 is the model as it is;
above 1 whatever the tags change is pushed further. Nothing is trained. It costs two sequences a clip. Round 6's TTS,
round 6's 2,617 rows, round 6's Whisper, recall / precision:

| kind | rows | clean, 1 | clean, 1.5 | clean, 2 | clean, 3 | carrying, 1 | carrying, 2 | no speaker, 1 | no speaker, 2 |
|---|---|---|---|---|---|---|---|---|---|
| happy | 825 | 0.51 / 0.74 | 0.68 / 0.79 | 0.75 / 0.79 | 0.81 / 0.78 | 0.64 / 0.69 | 0.83 / 0.74 | 0.68 / 0.77 | 0.84 / 0.78 |
| breathes | 590 | 0.52 / 0.57 | 0.66 / 0.59 | 0.75 / 0.61 | 0.83 / 0.63 | 0.59 / 0.64 | 0.83 / 0.66 | 0.67 / 0.65 | 0.86 / 0.64 |
| laughs | 432 | 0.54 / 0.89 | 0.77 / 0.89 | 0.80 / 0.86 | 0.83 / 0.79 | 0.64 / 0.91 | 0.84 / 0.83 | 0.56 / 0.92 | 0.77 / 0.87 |
| fast | 271 | 0.25 / 0.59 | 0.39 / 0.66 | 0.49 / 0.65 | 0.56 / 0.67 | 0.39 / 0.69 | 0.58 / 0.72 | 0.44 / 0.78 | 0.59 / 0.82 |
| slow | 253 | 0.63 / 0.67 | 0.77 / 0.67 | 0.84 / 0.72 | 0.92 / 0.76 | 0.71 / 0.64 | 0.87 / 0.72 | 0.70 / 0.69 | 0.88 / 0.76 |
| angry | 230 | 0.13 / 0.83 | 0.18 / 0.72 | 0.33 / 0.83 | 0.46 / 0.86 | 0.36 / 0.68 | 0.53 / 0.75 | 0.49 / 0.76 | 0.81 / 0.87 |
| loud | 219 | 0.05 / 0.55 | 0.18 / 0.66 | 0.26 / 0.69 | 0.47 / 0.67 | 0.09 / 0.59 | 0.38 / 0.71 | 0.15 / 0.73 | 0.49 / 0.78 |
| soft | 207 | 0.10 / 0.47 | 0.28 / 0.84 | 0.42 / 0.84 | 0.64 / 0.82 | 0.21 / 0.76 | 0.61 / 0.88 | 0.40 / 0.72 | 0.82 / 0.82 |
| pause | 205 | 0.16 / 0.59 | 0.19 / 0.61 | 0.25 / 0.65 | 0.32 / 0.73 | 0.12 / 0.57 | 0.27 / 0.62 | 0.17 / 0.51 | 0.32 / 0.64 |
| sad | 202 | 0.11 / 0.85 | 0.17 / 0.97 | 0.28 / 0.92 | 0.47 / 0.93 | 0.12 / 0.86 | 0.33 / 0.93 | 0.38 / 0.93 | 0.76 / 0.94 |
| sniffs | 200 | 0.52 / 0.86 | 0.57 / 0.88 | 0.53 / 0.84 | 0.56 / 0.87 | 0.68 / 0.88 | 0.70 / 0.92 | 0.61 / 0.94 | 0.62 / 0.91 |
| gasps | 156 | 0.04 / 0.86 | 0.07 / 0.73 | 0.08 / 0.65 | 0.16 / 0.74 | 0.08 / 0.86 | 0.15 / 0.77 | 0.06 / 0.71 | 0.16 / 0.78 |
| coughs | 118 | 0.14 / 0.77 | 0.27 / 0.80 | 0.19 / 0.68 | 0.19 / 0.73 | 0.19 / 0.71 | 0.26 / 0.76 | 0.19 / 0.81 | 0.20 / 0.69 |
| surprised | 66 | 0.20 / 0.81 | 0.29 / 1.00 | 0.35 / 0.88 | 0.50 / 0.92 | 0.45 / 0.91 | 0.68 / 1.00 | 0.42 / 0.82 | 0.59 / 0.90 |
| cries | 39 | 0.08 / 1.00 | 0.15 / 0.60 | 0.18 / 0.58 | 0.13 / 0.42 | 0.15 / 0.60 | 0.08 / 0.20 | 0.22 / 0.57 | 0.30 / 0.33 |
| fearful | 39 | 0.05 / 1.00 | 0.15 / 0.86 | 0.15 / 0.86 | 0.26 / 0.71 | 0.08 / 0.43 | 0.46 / 0.95 | 0.23 / 0.50 | 0.36 / 0.74 |
| clears throat | 34 | 0.21 / 0.64 | 0.32 / 0.79 | 0.15 / 0.56 | 0.35 / 0.67 | 0.29 / 0.67 | 0.21 / 0.70 | 0.21 / 0.78 | 0.32 / 0.69 |
| sighs | 27 | 0.41 / 0.69 | 0.41 / 0.79 | 0.41 / 0.69 | 0.42 / 0.79 | 0.59 / 0.84 | 0.48 / 0.76 | 0.44 / 0.75 | 0.41 / 0.85 |
| all but delivery | 3,195 | 0.38 / 0.72 | 0.50 / 0.75 | 0.56 / 0.75 | 0.63 / 0.75 | 0.48 / 0.73 | 0.65 / 0.75 | 0.52 / 0.76 | 0.69 / 0.77 |
| WER of the words | | 0.276 | 0.319 | 0.323 | 0.382 | 0.272 | 0.289 | 0.311 | 0.343 |

- **Guidance does what no change of labels did.** In the clean voices recall goes from 0.38 to 0.56 at scale 2 and
  0.63 at scale 3 at the same precision; with no speaker from 0.52 to 0.69. A named clean voice under guidance (0.56
  at scale 2) now returns more tags than no speaker without it (0.52), so a tag can be asked of a chosen voice.
- **It is the phrase-long kinds that gain most.** Anger with no speaker 0.49 to 0.81, sadness 0.38 to 0.76, soft
  0.40 to 0.82, laughs in clean voices 0.54 to 0.80. Gasps, coughs, crying, pauses and throat clearing stay under
  0.35 at any scale.
- **The outside judge agrees** (`sounds_round6_guided.json`). The median AudioSet probability of a generated laugh
  goes from 0.29 at scale 1 to 0.64 at scale 2 (recorded laughs: 0.53), and 78% pass the export's threshold against
  49% (recorded 80%). A generated cough stays at 0.01 to 0.03 against 0.42 recorded, crying 0.01 to 0.09 against
  0.25. Guidance amplifies what the model performs; a sound it barely makes stays faint.
- **Delivery, measured on the audio** (`delivery_round6_*_g*.json`, tagged minus plain, median, clean voices at
  scale 1, 2 and 3): `<fast>` +0.63, +1.64, +2.37 syllables a second; `<slow>` -0.97, -1.59, -1.89; `<loud>` +2.5,
  +4.5, +6.1 dB; `<soft>` -3.3, -7.9, -12.9 dB. The share of rows that move the tag's way reaches 86% to 96% at scale
  2. No speaker at scale 2: +1.99, -1.78, +6.7 dB, -17.1 dB.
- **The price is the words.** The word error rate of the generated speech under the same Whisper rises from 0.28 to
  0.32 at scale 2 and 0.38 at scale 3 in the clean voices. Scale 1.5 to 2 is the useful range.

## The round trip's tags in the release (`scripts/roundtrip_release.py`, `results/roundtrip/release_config.json`)

`Scicom-intl/Melati` carries a third configuration, `roundtrip`, one row for every segment row of the default
configuration (937,264; join on `id`):

- `confirmed_text`: the row's text with the tags of round 3, which are the candidate tags a held-out Whisper wrote
  too, with `<fast>`, `<slow>`, `<loud>` and `<soft>` spans from the audio's own syllable rate and level. 326,476
  rows keep a tag; 31,077 rows whose re-transcript is far from their text keep none.
- `syllable_rate` and `level_db`: the measurements behind the delivery spans, so another threshold can be drawn.
- `split`: train or test as every round used it (56,895 test rows, 78 recordings).

Kept against candidates: happy 174,451 of 199,847 spans, breathes 81,453 of 82,373, angry 45,159 of 60,496, laughs
42,987 of 47,745, pauses 3,885 of 17,028, gasps 1,181 of 2,194, sniffs 895 of 1,277, sad 794 of 5,060, coughs 476
of 2,530, cries 444 of 1,817. Disgust, fear, surprise, hums, sneezes and whispering are dropped. The default
configuration's `tagged_text` is unchanged. The film, cartoon and Emilia-NV rows of the later rounds are not in the
release, so their votes are not either.

## The released recogniser (`roundtrip/stt_release.py`, `roundtrip/stt_card.py`, `roundtrip/stt_bench.py`)

**The fourth version** (2026-12-14, `roundtrip/revote.py`, `roundtrip/timed.py`, `roundtrip/timed_eval.py`,
`results/roundtrip/stt_v4*.json`, `timed_v4*.json`, `revote_v4*.json`) continues the third for one pass with two
changes. Timestamps: each row's text is written again with Whisper's timestamp tokens around every sound tag and
every phrase, at the times of the release's word alignment and events (1,447,721 of 1,447,729 rows), and a row is
shown that way half of the time. A vote: two recognisers that never trained on a row's recording and
Multilingual-NVASR label the training rows again (688,848 rows), and a laugh, breath, cough or sigh is kept or added
where two of the row's label, the held-out recogniser and Multilingual-NVASR have it. Three candidates were trained.
With the vote free to remove tags it drops far more than it adds (laughs 115,199 to 89,947, breaths 182,879 to
154,255), and both candidates trained on those rows, one from the second version and one from the third, lose
laugh recall on NonverbalTTS (0.55 and 0.61 against the third version's 0.79, at 0.84 and 0.83 precision). The
released candidate lets the vote add laughs and breaths but not remove them (`revote.py --keep laughs --keep
breathes`: laughs 120,002, breaths 189,518, 11,891 rows changed; coughs 3,557 to 2,230 and sighs 388 to 301 by two
of three). Against the third version: NonverbalTTS laughs 0.79 / 0.73 to 0.79 / 0.75, breaths 0.44 / 0.94 to 0.49 /
0.92, coughs 0.45 / 0.81 to 0.59 / 0.89, happy 0.47 to 0.41 found; NVSpeech breaths 0.59 to 0.62, coughs 0.06 to
0.08; Scribe coughs 0.25 to 0.32; YODAS2 test 0.50 / 0.69 to 0.54 / 0.67; FLEURS Malay 9.0% to 9.3%, Mandarin 14.3%
to 14.0%; word error on round 6's recorded rows 11.1% to 12.0%, on 4,000 held-out rows 11.3% to 11.4%. Asked for
timestamps it answers in well-formed segments on 3,998 of 4,000 held-out rows; 762 of 858 reference sound tags get
a segment of their own (674 and 677 for the other two candidates), 86% of those start within 0.5 s of the
reference (median 0.02 s), and 99% of its word segments start within 0.2 s. Multilingual-NVASR still finds twice
its breaths on NonverbalTTS (0.89). The release check now also asks for timestamps (`stt_release.py check
--timestamps`).

As the judge of the generated speech it agrees with the third version (`roundtrip/judge_compare.py`,
`results/roundtrip/rejudge_v4.json` against round 6's recogniser, `rejudge_v4_v3.json` against the third version).
Over eleven tagged generations of round 6's rows, recall is within 0.01 of the third version's and precision level
with it or 0.01 lower:
round 6's TTS with no speaker named 0.59 / 0.64 (the third version 0.60 / 0.65, round 6's recogniser 0.53 / 0.76),
guided at scale 2 0.73 / 0.64, self-training round 4 0.69 / 0.65 with short sounds 0.54. On the 2,617 untagged
generations with no speaker it writes 787 tags (the third version 816, round 6's recogniser 458). The tags it
writes unasked are mostly breaths and laughs: with no speaker named it finds 0.85 of the asked breaths and 0.80 of
the asked laughs at 0.49 and 0.60 precision, where round 6's recogniser found 0.72 and 0.60 at 0.68 and 0.93.

Whether those unasked tags are sounds in the audio is asked of AudioSet's frame taggers, which never saw a Melati tag
(`roundtrip/unasked_check.py`, `results/roundtrip/unasked_v4.json`: each kind's rows split by asked or not and written
or not, with the taggers' peak in each group). Breaths are there: where the fourth version writes a breath nobody
asked for, the taggers hear one in 83% of rows (round 6's TTS, no speaker), against 98% for asked breaths it found and
26% for rows with neither; in the recorded rows the same split gives 84%. So round 6's labels leave out breaths that
real speech holds, and the TTS learned to breathe where none is written. Unasked laughs are faint: a median peak of
0.01 to 0.03, against 0.48 for asked laughs found, which is where the `agreed` laugh threshold (0.02) sits. A missed
cough is missing (median 0.005). Pauses are measured on the audio (`roundtrip/pause_check.py`,
`results/roundtrip/pause_round6.json`: the longest silence between the first and last speech frame, tagged against the
same row spoken plain): asked for a pause, round 6's TTS with no speaker makes that silence 0.26 s against 0.10 s and
longer in 65% of rows (guided 73%), against 48% in rows that ask none, while its Whisper judge finds 0.13 of the
pauses. A labelled pause in the recorded rows is 0.22 s against 0.12 s.

A TTS trained on the fourth version's labels does not perform more of them (round 8: `roundtrip/restore.py`,
`roundtrip/swap_text.py`, `roundtrip/pair_compare.py`, `results/roundtrip/round8_vs_round6.json`,
`score_round8b.json`, `sounds_round8b.json`, `unasked_round8b.json`, `pause_round8b.json`, `delivery_round8b_*.json`).
Round 6's training rows were given the `--keep laughs --keep breathes` vote's text (125,561 rows changed) and the TTS
trained again from the released model with round 6's recipe; a control trained on round 6's own text with the same
rows and steps, since round 6's model was lost with its box. The control reproduces round 6 (no speaker named, the
fourth version judging: 0.58 / 0.62 against 0.59 / 0.64). On the same rows and the same asked tags, with no speaker
named, round 8 returns 0.53 / 0.71 of the tags against the control's 0.60 / 0.69 (round 8's text) and 0.53 / 0.65
against 0.58 / 0.62 (round 6's text); short sounds 0.27 against 0.31 and 0.32; word error 0.29 against 0.32 and 0.28
against 0.28. The loss is in laughs (0.50 against 0.73 and 0.62 against 0.79) and throat clearing (0.37 against 0.71);
surprise rises (0.57 against 0.35) and gasp and pause precision with it. The outside taggers say why: a laugh round 8
was asked for peaks at a median 0.02 against the control's 0.23 (AUC 0.83 against 0.93). Most likely the vote put back
laughs as faint as the `agreed` threshold allows, and the TTS learned the tag as a faint laugh. Round 8 writes
fewer unasked breaths (239 rows against 390) and laughs (124 against 176). Guided at scale 2, round 8 returns 0.72 /
0.73 on its own text and the control 0.72 / 0.62 on round 6's (not the same asked tags). Delivery is unchanged
(loud +3.2 dB against +3.8, soft -8.8 against -8.5, fast +1.05 syl/s against +0.95). Ran on one shared box from
the parts that survive: round 1's rows, the Hub's `roundtrip` configuration and the vote's folder.

**The third version** (2026-12-13, `roundtrip/retext.py`, `roundtrip/bench_report.py`, `results/roundtrip/stt_v3*.json`)
continues the second over Melati's own labels only: round 6's podcast rows with their sounds re-drawn at the `agreed`
thresholds and the release's four confirmed tags (126,308 rows changed), 60,000 film and cartoon rows, the YODAS2
random and mined rows in 16 languages (333,207), and Common Voice 22 in 77 languages twice; one pass, learning rate
5e-6, 3,112 steps. Against the second version: NonverbalTTS laughs 0.36 / 0.91 to 0.79 / 0.73, breaths 0.21 / 0.93
to 0.44 / 0.94, coughs 0.28 / 0.80 to 0.45 / 0.81; NVSpeech's Mandarin laughs 0.04 to 0.40 found at 0.87 precision,
breaths 0.04 to 0.59; Scribe laughs 0.22 to 0.34, throat clearing 0.09 to 0.22; YODAS2 test 0.26 / 0.61 to 0.50 /
0.69 (Mandarin 0.01 to 0.41) with word error lower in every language (German 9.2% to 5.0%); FLEURS Malay 9.2% to
9.0%, Mandarin 15.2% to 14.3%, Cantonese 16.6% to 14.9%. It writes more laughs and breaths than before, so their
precision falls where the reference is strict (NonverbalTTS laughs 0.91 to 0.73). The sections below describe the
first two versions.

Round 6's Whisper is public as
[Scicom-intl/Melati-Tags-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Melati-Tags-Whisper-Large-V3)
(CC BY-NC 4.0, as the dataset). `deploy/box_rt_release_stt.sh` draws the card from the result files, stages the
weights, runs the card's own snippet on recorded test rows, uploads to a private repository, runs the snippet again
from the Hub in an empty cache, and only then opens it. The TTS is not released.

- **The generation config is what makes it usable.** Stock large-v3 suppresses `[` and `<` at decoding, so a
  repository shipped with the stock list writes no tag at all. The released config is the base model's with the
  task stated, `suppress_tokens` cleared and `forced_decoder_ids` cleared. From the Hub, 96 tagged test rows return
  0.80 of their tags at 0.88 precision with the language given and the same with nothing passed
  (`results/roundtrip/stt_release_check.json`).
- **What the fine-tune cost in words** (`stt_bench.py`, `results/roundtrip/stt_fleurs.json`: FLEURS test, read
  speech, greedy, the language given, tags removed): Malay 8.9% word error rate against 8.0% for whisper-large-v3,
  English 5.8% against 5.2%, Indonesian 7.2% against 6.2%. Mandarin 53.7% character error rate against 10.1%.
- **The Mandarin number is a loop, not lost words** (`stt_loops.py`, `results/roundtrip/stt_fleurs_loops.json`).
  In 62 of the 945 Mandarin clips greedy decoding repeats one filler syllable (嗯) until the token limit, which the
  transcription stage's own test finds (the answer's bytes compress by more than 2.4). Without those clips the
  error is 11.4% against 10.1%, and most answers are character for character stock Whisper's. Whisper's temperature
  fallback (decode again at 0.2 to 1.0 while the tokens compress by more than 1.35) leaves 4 looped clips and gives
  13.6% over all 945; capping the answer at 15 tokens a second only shortens the loops (34.0%). No Malay, English or
  Indonesian clip loops under any of the three decodings, and stock Whisper loops on none. The card's Use section
  gives the fallback for audio outside Malay and English.
- **Tags on read speech.** In the 647 to 945 clips of a language it writes 2 to 4 emotion tags and 0 to 32 sounds
  other than a breath or a pause (English: 17 laughs, 15 sniffs). Breaths and pauses are written often (Malay: 689
  in 749 clips), which read speech does hold.
- **A caution for the Emilia-NV rows.** Those clips are Mandarin, where greedy decoding loops on some clips. A
  looped answer carries no tag, so it can only lower how many rows are confirmed. The confirmation there
  (`roundtrip/confirm.py`) uses only the kinds of tag it writes in a row, never its words. The agreement with
  NVSpeech measured on Emilia-NV earlier (`results/emilia_nv/`) is the pipeline's, whose transcription model and
  tag heads are other models.
- **The second version (2026-12-08) does not loop** (`results/roundtrip/stt_fleurs_zh.json`,
  `stt_fleurs_loops_zh.json`, `score_round6_sttzh.json`, `stt_zh_replay.json`). Round 6's Whisper trained one more
  pass (603 steps, learning rate 5e-6) over 120,000 of its tagged rows and 34,351 Common Voice 22 clips in 77
  languages, 6,000 of them Mandarin, with Common Voice's zh-TW transcripts put into simplified characters (OpenCC
  t2s; FLEURS's Mandarin and Melati's Mandarin rows are written that way). Greedy, the language given, tags removed:
  no looped clip in Malay, English, Indonesian, Mandarin or Cantonese; Mandarin 15.2% character error against 10.1%
  for stock large-v3 (first version 53.7% greedy, 13.6% with the fallback), Cantonese 16.6% against 21.6%, Malay
  9.2%, English 6.0%, Indonesian 7.6% (each 0.2 to 0.4 points over the first version). It writes a tag in 60 of the
  749 Malay clips against 519. On round 6's recorded test rows the tags hold kind by kind (emotion and sound tags
  0.82 recall, 0.91 precision, against 0.82 and 0.92) and the word error rate falls from 13.5% to 12.7%. A first
  try with the zh-TW transcripts left traditional scored within 0.3 points of it everywhere. The card
  (`stt_card.py`'s `FILES`) reads these files; the first version's are kept for its note on what changed.

## A recogniser continued on acted and synthetic speech (`roundtrip/expr_sets.py`, `results/roundtrip/stt_expre*.json`)

The third run below is released for research as
[Expressive-Tags-Whisper-Large-V3](https://huggingface.co/Scicom-intl/Expressive-Tags-Whisper-Large-V3), a repository
of its own, since it is no longer trained on Melati alone (`roundtrip/expr_card.py`; `deploy/box_rt_release_stt.sh`
with `CARD=roundtrip.expr_card`). Six sets of acted and synthetic expressive speech (`expr_sets.READERS`; 107,672 clips kept, 567 h)
hold kinds Melati's rows seldom do: crying, gasps, hums, groans, screams. Every source tag is mapped to Melati's
kinds or dropped, a clip's words are the recogniser's own where they stay within 0.15 character error of the script,
and a prompted tag stays only where a labeller hears it. The recogniser was continued for one pass over the six sets
and Melati rows under three label rules (`stt_expressive.json`, `stt_expre.json`, `expr_confirm_v3a.json`):

| Labels of the six sets | Continued from | NonverbalTTS laughs | breaths | word error |
|---|---|---|---|---|
| the second version's words and breaths, prompted tags confirmed | third version | 0.43 / 0.89 | 0.33 / 0.92 | 11.8% |
| the third version's words, breaths and pauses | third version | 0.36 / 0.77 | 0.42 / 0.93 | 13.8% |
| the third version's, with its laughs, coughs, throat clearing, delivery and emotions adopted | fourth version | 0.70 / 0.71 | 0.44 / 0.94 | 10.2% |
| (the fourth version itself) | | 0.79 / 0.75 | 0.49 / 0.92 | 10.0% |

The first two rules lost the laughs on real speech. Their labels held only the laughs a script asked for, so a laugh
the recogniser heard and no script named was a laugh the label left out, and 567 h of such labels taught it not to
write them. Under the third rule (`expr_sets confirm --adopt`) the label takes what the labeller hears, except the
kinds it writes far too often on acted speech (sighs, sniffs, gasps, crying, groans, screams, hums, sneezes:
`--leave`), which stay the sources' own.

The third run beside the fourth version it started from:

- **Real speech is within a few points.** NVSpeech laughs 0.42 / 0.87 (0.40 / 0.89), breaths 0.61 / 0.72 (0.62 /
  0.72); Scribe laughs 0.33 / 0.96 (0.35 / 0.96); NonverbalTTS coughs 0.59 / 0.89 (the same); YODAS2 test 0.54 / 0.68
  (0.54 / 0.67); round 6's rows 0.76 / 0.74 at 11.6% word error (0.76 / 0.76 at 12.0%).
- **What it costs.** NonverbalTTS laughs 39 of 56 found against 44. On 4,000 held-out Melati rows 12.4% word error
  against 11.4%, and a tag in 436 of 2,476 untagged rows against 355. FLEURS Malay 9.6% against 9.3%, with a tag in
  107 clips against 80. On round 6's rows sighs 0.52 found against 0.74 (27 rows) and gasps 0.49 against 0.63 (156).
- **Timestamps hold**: well formed in 3,998 of 4,000 rows, 761 of 858 reference sound tags a segment of their own,
  86% of those starting within 0.5 s (`timed_expre.json`).
- **The six sets' held-out clips** (5,111 clips, 10,556 tags, `stt_expre_heldout.json`): 0.80 / 0.82 against 0.84 /
  0.69. The kinds the sources supply: crying 0.81 / 0.74 (0.71 / 0.29), gasps 0.39 / 0.77 (0.21 / 0.28), hums 0.71 /
  0.62 (none written), screams 0.95 / 0.75 (0.75 / 0.61), groans 0.50 / 0.46 (0.18 / 0.34), throat clearing 0.91 /
  0.79 (0.55 / 0.79). The adopted kinds on these clips are the third version's own output, so they say nothing for
  or against either model; the sources' kinds do not depend on it.

## A loss weighted on the event's frames (`roundtrip/event_times.py`, `pack.py --events`, `tts_train.py --event-weight`)

The sounds that fail are a fraction of a second inside a clip of several, so their speech tokens are a small part
of the loss. `event_times.py` reads where each point tag's sound is from the row's word times (the gap between the
words around the tag, 0.1 s either side, 0.2 to 4 s), `pack.py --events` marks those speech tokens in the blocks
(159,856 of 1,125,872 documents, 7.5 M of 382 M tokens), and `tts_train.py --event-weight 4` counts their loss four
times. Same rows, blocks, epochs and start as round 6's TTS. Round 6's rows and Whisper, all tags but delivery,
recall / precision (`score_round6_weighted.json`, `sounds_round6_weighted.json`):

| | round 6's TTS | weighted loss |
|---|---|---|
| clean voices | 0.38 / 0.73 | 0.39 / 0.73 |
| carrying voices | 0.50 / 0.74 | 0.49 / 0.73 |
| no speaker | 0.53 / 0.76 | 0.54 / 0.76 |
| clean voices, guidance 2 | 0.56 / 0.75 | 0.56 / 0.74 |
| no speaker, guidance 2 | 0.69 / 0.77 | 0.69 / 0.76 |

- **It changed nothing that can be measured.** Every condition is within 0.01 of round 6's TTS, and on round 5's
  rows under round 5's Whisper it is 0.39 / 0.72 clean and 0.53 / 0.79 with no speaker against 0.38 / 0.72 and
  0.53 / 0.79.
- **The short events did not move.** Gasps 0.03 to 0.16 (round 6: 0.04 to 0.16), coughs 0.19 to 0.26 (0.12 to
  0.26), pauses 0.15 to 0.35 (0.11 to 0.32), crying 0.03 to 0.19 (0.05 to 0.30) over the five conditions; differences
  of that size on 39 to 205 rows are noise. The outside judge agrees: a generated cough's median probability is 0.007
  with either model (recorded 0.42), a gasp 0.07 against 0.06 (0.17).
- **So four times the weight on 2% of the tokens is not what these sounds lack.** Labels (three rounds), the weight
  of their frames and guidance have each been tried; only guidance and the choice of voice move the round trip, and
  they move the kinds that colour a phrase.

## Emilia-NV rows where two labellers agree (`scripts/emilia_nv_rt.py`, `roundtrip/confirm.py`)

The rare kinds have few training rows in Malay. Emilia-NV (NVSpeech's 174,179 Mandarin clips, CC BY-NC-SA 4.0)
went through the pipeline, which gave its rows the 23-kind candidate tags, and each clip carries the kinds of
NVSpeech's own paralinguistic recogniser. Round 6's Whisper labelled 77,875 of those rows (`split:label`). The
words cannot be matched in Mandarin, so `confirm.py` agrees by row: a candidate tag stays at its place if round 6's
Whisper wrote the same kind anywhere in the row or NVSpeech wrote it for the clip, and a kept row must hold one of
the rare kinds or a pause (`results/emilia_nv/confirm_part_{a,b}.json`; coughs and sighs were kept mostly on
NVSpeech's word, emotions and pauses on the Whisper's alone). 9,251 rows (10.6 h) remained: surprised
2,823, pauses 2,333, sad 1,297, sighs 927, coughs 732, gasps 710, fearful 391, sniffs 312, clears throat 158,
crying 90, against round 6's train rows' 2,108, 5,225, 2,827, 246, 577, 1,714, 933, 702, 111 and 783
(`results/roundtrip/round7_join.json`). Their transcripts are the pipeline's, so the words are Mandarin. They were
joined with round 6's rows and packed with the event weights of the previous section (1,147,605 documents,
`round7_pack.json`), and the TTS trained as the weighted one. Anything trained on these rows is CC BY-NC-SA.

Round 6's rows and Whisper, all tags but delivery (`score_round7_nv.json`, `sounds_round7_nv.json`):

| | weighted loss | with Emilia-NV rows |
|---|---|---|
| clean voices | 0.39 / 0.73 | 0.38 / 0.71 |
| carrying voices | 0.49 / 0.73 | 0.48 / 0.72 |
| no speaker | 0.54 / 0.76 | 0.53 / 0.76 |
| clean voices, guidance 2 | 0.56 / 0.74 | 0.58 / 0.75 |
| no speaker, guidance 2 | 0.69 / 0.76 | 0.72 / 0.77 |

- **No condition moved by more than 0.02.** Round 5's rows under round 5's Whisper: 0.38 / 0.72 clean and 0.53 /
  0.78 with no speaker (`score_round7_nv_stt5.json`), against 0.39 / 0.72 and 0.53 / 0.79. The word error rate of
  the generated speech fell a little, 0.278 to 0.260 in the clean voices.
- **The kinds the rows were chosen for did not rise.** Over the five conditions gasps 0.02 to 0.11 (weighted loss
  0.03 to 0.16), pauses 0.07 to 0.32 (0.15 to 0.35), crying 0.03 to 0.22 (0.03 to 0.19), coughs 0.19 to 0.32 (0.19
  to 0.26), fear 0.00 to 0.49 (0.08 to 0.49). Throat clearing (34 test rows) and sighs (27) rose under guidance
  (0.24 to 0.44, 0.41 to 0.85), on too few rows to trust. The outside judge puts a generated cough at a median
  probability of 0.006 (weighted loss 0.007, recorded 0.42) and a gasp at 0.06 (0.07, recorded 0.17).
- **Delivery holds** (`delivery_round7_nv*.json`): fast +0.78 syllables a second in the clean voices, slow -1.01,
  loud +2.2 dB, soft -2.8 dB (weighted loss +0.84, -0.88, +2.2, -3.3).
- **So more rows of a rare sound, from another language and another labeller, do not make the TTS produce it.**
  With labels (three rounds), the weight of their frames and now twice the rows of most rare kinds tried, the short
  events stay where they were. What has moved them is guidance at generation, and only for kinds the model already
  performs.

## Self-training: the TTS learns from its own best takes (`roundtrip/self_train.py`)

No labeller is added here, only compute. Each round, the previous round's TTS speaks the train rows that ask for a
rare kind: 32 takes a row and voice for rows with a short sound, 8 for the rest. Round 6's Whisper and the frame
taggers judge every take. A take passes if the Whisper writes back every kind it asks for and no other, its words
are close to the text, and each sound the frame taggers can hear peaks at least as high as the recorded median. The
best passing take of each row joins 60,000 recorded rows, and the TTS trains one more epoch on them. The control
(`c1`) is the same training on the recorded rows alone.

| round | takes | passed | kept | coughs kept | gasps kept | crying kept |
|---|---|---|---|---|---|---|
| 1 | 442,120 | 7.2% | 13,815 | 147 | 67 | 24 |
| 2 | 546,588 | 8.7% | 16,967 | 529 | 279 | 83 |
| 3 | 546,377 | 12.1% | 20,024 | 743 | 569 | 146 |
| 4 | 546,231 | 15.3% | 22,135 | 897 | 1,062 | 258 |
| 5 | 546,233 | 17.7% | 23,433 | 1,007 | 1,510 | 318 |

The pass rate rises each round: the model makes more takes the judges accept (`self{1,2,3,4,5}_select.json`).

Round 6's rows and Whisper. Short sounds (gasps, coughs, crying, pauses, sighs, throat clearing, sniffs) found, then
all tags but delivery as recall / precision (`score_self*.json`):

| | control | round 1 | round 2 | round 3 | round 4 | round 5 |
|---|---|---|---|---|---|---|
| clean voices, short sounds | 0.22 | 0.28 | 0.31 | 0.37 | 0.38 | 0.43 |
| carrying voices, short sounds | 0.29 | 0.36 | 0.39 | 0.43 | 0.48 | 0.53 |
| no speaker, short sounds | 0.24 | 0.34 | 0.40 | 0.43 | 0.52 | 0.52 |
| no speaker, guidance 2, short sounds | 0.39 | 0.44 | 0.47 | 0.56 | 0.58 | 0.62 |
| clean voices, all tags | 0.37 / 0.70 | 0.39 / 0.71 | 0.38 / 0.71 | 0.40 / 0.71 | 0.39 / 0.71 | 0.43 / 0.72 |
| no speaker, all tags | 0.50 / 0.75 | 0.53 / 0.77 | 0.54 / 0.77 | 0.56 / 0.77 | 0.58 / 0.76 | 0.59 / 0.76 |
| no speaker, guidance 2, all tags | 0.70 / 0.77 | 0.73 / 0.78 | 0.73 / 0.79 | 0.75 / 0.79 | 0.75 / 0.78 | 0.77 / 0.80 |
| no speaker, word error rate | 0.29 | 0.24 | 0.21 | 0.22 | 0.20 | 0.23 |

- **The short sounds rise every round, at the same precision.** With no speaker named they go from 0.24 to 0.52 in
  four rounds. Coughs 0.16 to 0.43, throat clearing 0.29 to 0.50, pauses 0.15 to 0.45. Labels, frame weights and
  more rows had left these flat.
- **The outside judge hears it too** (`sounds_self*.json`). A generated cough's median probability is 0.008 for the
  control, then 0.036, 0.089, 0.231, 0.358 and 0.519 (recorded 0.42: round 5's coughs are louder than recorded ones). Throat clearing 0.03 to 0.16 in round 3 and 0.12 in round 4 (recorded 0.25), sniffs
  0.14 to 0.39 (0.25).
- **Gasps and crying move last.** Through round 3 they stayed flat (gasps 0.03 to 0.09 found, crying 0.08 to 0.05),
  because few takes passed for them. Round 4 kept nearly twice round 3's gasps and crying takes (1,062 and 258), and gasps
  went to 0.27, crying to 0.18; their generated medians to 0.11 and 0.10 (recorded 0.17 and 0.25).
- **The words get better, not worse.** Word error rate 0.29 to 0.20 with no speaker by round 4: a passing take must also say
  the text.
- **Delivery holds** (`delivery_self*_novoice.json`): fast +1.19 syllables a second, slow -1.27, loud +3.7 dB, soft
  -7.6 dB with no speaker after round 3, +1.02, -1.24, +4.3, -7.6 after round 4 (control +1.08, -1.28, +3.3, -9.7).
- On round 5's rows under round 5's Whisper (`score_self*_stt5.json`), no speaker: 0.49 / 0.76 (control) to 0.55 /
  0.78 (round 3), 0.57 / 0.77 (round 4) and 0.58 / 0.78 (round 5).
- **Self-training is the first change since guidance that moves the short sounds.** With no speaker named the gains
  are 0.10, 0.06, 0.03, 0.09 and 0.00 a round. Round 4's gain came from the kinds that had not moved, once enough of
  their takes passed.
- **Round 5 is where it stops with no speaker named.** Short sounds stay at 0.52, crying falls from 0.18 to 0.13 and
  the word error rate rises from 0.20 to 0.23, though more takes pass (17.7%). The named voices still gain (clean
  0.38 to 0.43, carrying 0.48 to 0.53), as does guidance (0.58 to 0.62).

### Again, from round 6's control and judged by the fourth version

The models above were lost with their box. The loop ran again from round 6's control (the TTS retrained for round 8),
with the released fourth version as the Whisper judge in place of round 6's. Each row also gets guided takes at
scale 2 (`self_train.py guided_rows`: 4 a row and voice for short sounds, 2 for the rest), beside vLLM's 32 and 8.
Each round keeps the best passing take of a row beside 60,000 recorded rows and trains 2 epochs at learning rate 1e-5
(`self4j_e*_select.json`, `self4j_e*_pack.json`).

| round | takes | passed | kept (rows) | coughs kept | gasps kept | crying kept |
|---|---|---|---|---|---|---|
| 1 | 364,742 | 6.1% | 8,187 (6,653) | 49 | 179 | 38 |
| 2 | 364,180 | 11.2% | 11,096 (8,771) | 75 | 520 | 56 |
| 3 | 363,467 | 15.6% | 12,820 (9,867) | 107 | 987 | 87 |
| 4 | 363,215 | 18.9% | 13,677 (10,323) | 132 | 1,247 | 99 |

Round 6's rows and tags, the fourth version judging (`compare_self4j_e*.json`; the control is round 6's control):

| | control | round 1 | round 2 | round 3 | round 4 |
|---|---|---|---|---|---|
| no speaker, all tags | 0.58 / 0.62 | 0.64 / 0.64 | 0.67 / 0.65 | 0.70 / 0.64 | 0.71 / 0.64 |
| no speaker, short sounds | 0.32 | 0.36 | 0.43 | 0.48 | 0.50 |
| clean voices, all tags | 0.46 / 0.60 | 0.47 / 0.59 | 0.50 / 0.60 | 0.51 / 0.60 | 0.52 / 0.60 |
| clean voices, short sounds | 0.26 | 0.30 | 0.36 | 0.36 | 0.41 |
| guidance 2, all tags | 0.72 / 0.62 | 0.76 / 0.65 | 0.77 / 0.61 | 0.79 / 0.62 | 0.78 / 0.64 |
| guidance 2, short sounds | 0.38 | 0.42 | 0.47 | 0.51 | 0.49 |
| no speaker, word error rate | 0.28 | 0.26 | 0.26 | 0.25 | 0.26 |

- **The judge sees a gain every round, shrinking**: 0.04, 0.06, 0.05 and 0.02 on short sounds with no speaker named,
  and none with guidance in round 4. By kind, round 4 against the control: coughs 0.44 against 0.29, gasps 0.28
  against 0.05, pauses 0.42 against 0.14, sadness 0.77 against 0.37, surprise 0.78 against 0.33; crying flat (0.15
  against 0.18).
- **The outside judge hears less of it than in the first run** (`sounds_self4j_e*.json`). A generated cough's median
  probability is 0.005 for the control, 0.009 after round 1 and 0.07 after round 4 (recorded 0.41); gasps 0.06 to
  0.12 (0.17); laughs 0.27 to 0.50 (0.55). Few takes of the faint kinds pass the loudness bar: 12% of round 4's cough
  takes peak at the recorded median, 5% of crying takes, against 92% of the emotion takes.
- **Delivery holds** (`delivery_self4j_e*_n.json`): after round 4 with no speaker, fast +1.20 syllables a second, slow
  -1.21, loud +4.2 dB, soft -10.5 dB.

The expressive sets were tried as training rows from the same control (`expressive_x5_vs_c5.json`): 23,726 rows (143
h) of acted and synthetic speech asking a sound or emotion beyond breaths and pauses, beside the same 60,000 recorded
rows, against those 60,000 alone. They make the TTS worse: with no speaker named 0.53 / 0.55 against 0.59 / 0.63,
sadness 0.19 against 0.42, throat clearing 0.40 against 0.69; only crying rises (0.23 against 0.10). Guided, short
sounds rise (0.45 against 0.38) at lower precision (0.50 against 0.62).

## Tags re-drawn by agreement with outside labellers (`roundtrip/agree.py`, `roundtrip/outside.py`, `scripts/agreed_release.py`)

The release's thresholds favour precision, so short sounds are rare in it. Here they are set by two outside
labellers instead: NVSpeech's tags on 170,239 Emilia-NV clips and ElevenLabs Scribe's on 15,824 English clips.

1. **Peaks.** `candidates.py --peaks` stores, for every row, each kind's highest confidence from each of Melati's
   labellers (AudioSet, the gap head, the frame head).
2. **Thresholds.** `agree.py` searches each labeller's threshold for the highest mean kappa with the outside labellers
   (`roundtrip/candidates_agree.json`, `results/retag/agree.json`). Laughs go from kappa 0.39 to 0.53, coughs 0.21
   to 0.29, throat clearing 0.25 to 0.52, sniffs 0.38 to 0.40, breaths 0.22 to 0.24. These labels on every row are
   P1.
3. **A vote.** Two Whispers (g0, g1) trained on P1, each on half of the recordings, labelled the other half. V1 keeps a
   tag where two of P1, g and round 3's held-out Whisper put it. A kind is voted on only if the vote agrees with the
   outside labellers at kappa 0.2 or more (`results/retag/outside_v1.json`, `vote_v1.json`).
4. **A second loop.** Two more Whispers (t0, t1) trained on V1, and V2 voted P1, g and t
   (`outside_v2.json`, `vote_v2.json`).

Mean kappa with the outside labellers, on 55,583 rows of their clips:

| kind | P1 | g0 | t0 | vote P1+h0+g0 (V1) | vote P1+g0+t0 (V2) |
|---|---|---|---|---|---|
| laughs | 0.54 | 0.51 | 0.46 | 0.51 | 0.52 |
| clears throat | 0.49 | 0.45 | 0.43 | 0.42 | 0.48 |
| sniffs | 0.40 | 0.40 | 0.37 | 0.38 | 0.39 |
| coughs | 0.27 | 0.24 | 0.23 | 0.29 | 0.26 |
| breathes | 0.24 | 0.24 | 0.24 | 0.24 | 0.25 |
| sighs | 0.15 | 0.12 | 0.00 | 0.07 | 0.07 |
| gasps | 0.05 | 0.11 | 0.00 | 0.13 | 0.06 |

- **Nothing beats P1.** The votes are more precise but find less, so their kappa is P1's within 0.03. A Whisper
  trained on voted labels (t) is worse than one trained on P1 (g). A second loop does not help.
- **Sighs and gasps do not hold up.** No labeller reaches kappa 0.2 with the outside labellers on them. Crying is too
  rare in the outside clips to measure, so it is left out too.
- **So P1 ships**, as the dataset's configuration `agreed` (Hub commit 4cacd765, `results/retag/agreed_stats.json`). A kind is kept when an independent
  labeller agrees with it at kappa 0.4 or more and no outside labeller under 0.2: happy, angry, breathes, laughs,
  coughs, clears throat and sniffs. Against `tagged_text`, laughs go from 47,745 to 103,212, coughs 311 to 3,156,
  throat clearing 152 to 1,670, breaths 82,373 to 118,051. Sniffs fall from 1,277 to 674.

## Other languages: whole YODAS2 videos (`split.py --by-language`, `roundtrip/by_language.py`)

The released TTS fine-tuned on the 3,703 whole YODAS2 videos run through the pipeline: German, French, Japanese,
Korean, Mandarin and some English. Split by recording, 361 h train and 15 h test. The round-trip rows are up to 60
test rows of each kind in each language, 1,239 in all, each spoken by one of the four cleanest train voices of its own
language. Three epochs (1,425 steps, 20% of the documents name no speaker). The judge is the released tag-writing
Whisper (`Scicom-intl/Melati-Tags-Whisper-Large-V3`), which was trained on Malay and English rows only
(`results/roundtrip/score_yodas.json`, `yodas_by_language.json`, `yodas_split.json`).

Recall / precision over every tag kind. `real` is the judge on the rows' recorded audio, so it is the ceiling.
`named` is the fine-tuned TTS in a voice of the language, `no speaker` the same with no voice named, `released` the
TTS before fine-tuning.

| language | tags given | real | named | no speaker | released | tags written, untagged text |
| --- | ---: | --- | --- | --- | --- | ---: |
| German | 335 | 0.61 / 0.63 | 0.27 / 0.47 | 0.31 / 0.62 | 0.16 / 0.25 | 114 |
| French | 350 | 0.18 / 0.43 | 0.12 / 0.45 | 0.14 / 0.42 | 0.09 / 0.16 | 33 |
| Japanese | 154 | 0.52 / 0.57 | 0.21 / 0.31 | 0.29 / 0.49 | 0.10 / 0.10 | 53 |
| Korean | 221 | 0.72 / 0.25 | 0.42 / 0.23 | 0.62 / 0.31 | 0.45 / 0.18 | 177 |
| Mandarin | 256 | 0.27 / 0.56 | 0.16 / 0.65 | 0.17 / 0.56 | 0.08 / 0.13 | 23 |
| all six | 1,331 | 0.44 / 0.42 | 0.23 / 0.35 | 0.28 / 0.42 | 0.17 / 0.17 | 413 |

By kind, all languages together (real, no speaker): laughs 0.71 / 0.71 and 0.41 / 0.76; breathes 0.71 / 0.59 and
0.53 / 0.50; anger 0.36 / 0.54 and 0.32 / 0.57; happiness 0.50 / 0.56 and 0.21 / 0.46; sadness 0.16 / 0.59 and
0.13 / 0.61.

- **With no speaker named the TTS returns 65% of what the judge hears in recorded audio** (0.28 against 0.44), at the
  same precision. In the podcasts it was 0.61 against 0.81 (75%).
- **Anger comes back almost whole** (0.32 against 0.36), laughs at 0.41 with precision 0.76.
- **The judge limits the test.** It never heard these languages tagged: in recorded French and Mandarin it finds
  under 30% of the tags, fear and surprise not at all (57 and 129 given), and whispers, coughs and throat clearing are
  too few to count. Korean is the reverse: the judge writes many tags nobody gave (precision 0.25 on recorded audio).
- **Naming a voice costs tags**, as in Malay: 0.23 named against 0.28 with no speaker.
- The judge's transcripts differ from the pipeline's by 17 to 31% in characters or words, 59% in Mandarin (punctuation
  removed and both sides in simplified characters). The two disagree, so this is not the pipeline's error rate.

**A judge that has heard these languages.** The released Whisper one epoch more on the 361 h of train rows (980 steps
of 256 clips, rare kinds shown about 3,000 times; `results/roundtrip/score_yodas_ft.json`,
`yodas_by_language_ft.json`). Its transcripts now differ from the pipeline's by 3 to 8% (13.6% in English, 15 rows),
so it reads these languages as the pipeline does.

| language | real | named | no speaker | released | tags written, untagged text |
| --- | --- | --- | --- | --- | ---: |
| German | 0.63 / 0.82 | 0.34 / 0.56 | 0.40 / 0.73 | 0.29 / 0.31 | 101 |
| French | 0.36 / 0.74 | 0.17 / 0.69 | 0.27 / 0.60 | 0.22 / 0.23 | 23 |
| Japanese | 0.55 / 0.73 | 0.24 / 0.65 | 0.40 / 0.76 | 0.12 / 0.18 | 9 |
| Korean | 0.65 / 0.73 | 0.34 / 0.62 | 0.48 / 0.58 | 0.35 / 0.35 | 66 |
| Mandarin | 0.49 / 0.75 | 0.22 / 0.73 | 0.30 / 0.68 | 0.20 / 0.28 | 29 |
| all six | 0.53 / 0.76 | 0.26 / 0.62 | 0.36 / 0.66 | 0.24 / 0.27 | 235 |

By kind (real, no speaker): laughs 0.84 / 0.89 and 0.51 / 0.89; breathes 0.80 and 0.60; sadness 0.45 and 0.31 at
0.84 precision; anger 0.23 and 0.32; happiness 0.48 and 0.24; fear 0.09 and 0.12; surprise 0.13 and 0.02.

- **With no speaker named the TTS now returns 68% of what the judge hears in recorded audio** (0.36 against 0.53), at
  0.66 precision against 0.42 under the released judge. Untagged text gets 210 tags against 533.
- **Sadness, which the released judge barely heard, is performed**: 0.31 at 0.84 precision.
- Anger is found more often in the TTS's speech than in the recordings (0.32 against 0.23): the TTS speaks it more
  plainly than the people it learned from.
- Fear and surprise stay near zero on recorded audio too, so nothing can be said about the TTS there.
