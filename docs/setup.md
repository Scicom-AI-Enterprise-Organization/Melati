# Setting up and running Melati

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

