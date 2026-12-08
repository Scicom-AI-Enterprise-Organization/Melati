# The pipeline, stage by stage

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
writes a page to check them by ear. They are published as the dataset's `conversations` configuration.

