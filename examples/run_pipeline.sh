#!/bin/bash
# Your own recordings through the whole pipeline, after the setup in docs/setup.md. Linux, NVIDIA GPUs.
#
#   bash examples/run_pipeline.sh /path/to/audio out/
#
# Every model runs as a server (serve/cluster.json says which GPU each uses: edit it for your machine), and the
# pipeline is a client of them. Stages resume from what they wrote, so the same command continues a stopped run.
set -eu
AUDIO=$1; OUT=$2
cd "$(dirname "$0")/.."
. deploy/env.sh
PY=$MELATI_ROOT/.venv-melati/bin/python
mkdir -p "$OUT"
$PY -m melati.sources --dir "$AUDIO" --list "$OUT/sources.jsonl"                  # what to run
$PY serve/launch.py up --config serve/cluster.json                               # every model but the sound tagger
$PY serve/launch.py up --config serve/cluster_sounds.json                        # the sound tagger
$PY -m melati.run --sources "$OUT/sources.jsonl" --work "$OUT/work" --out "$OUT/export" \
    --endpoints "$MELATI_DATA/serve/endpoints.json" "$MELATI_DATA/serve_sounds/endpoints.json"
$PY -m melati.run --sources "$OUT/sources.jsonl" --work "$OUT/work" --out "$OUT/export" --assemble
echo "rows: $OUT/export/manifest/, audio: $OUT/export/audio/"
