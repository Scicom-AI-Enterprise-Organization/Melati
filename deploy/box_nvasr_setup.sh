#!/bin/bash
# An independent judge for the round trip: CharlesNi/Multilingual-NVASR (SenseVoice-Small fine-tuned to write
# nonverbal tags, NV-Bench's own scorer, CC BY-NC 4.0, zh/en), in its own environment with FunASR. It never saw
# Melati's labels, so what it hears in a clip is a third opinion beside Melati's pseudo-labels and the round trip's
# Whisper.
#
#   bash deploy/box_nvasr_setup.sh
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export UV_HTTP_TIMEOUT=300 HF_HOME=${HF_HOME:-$MELATI_DATA/hf} HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
IDX=()
[ -n "${PIP_MIRROR:-}" ] && IDX=(--index-url "$PIP_MIRROR")
V=$MELATI_ROOT/.venv-nvasr
[ -x "$V/bin/python" ] || uv venv -q -p 3.11 "$V"
uv pip install -q -p "$V/bin/python" "${IDX[@]}" torch==2.5.1 torchaudio==2.5.1 funasr==1.2.7 modelscope \
    sentencepiece soundfile soxr numpy pyarrow huggingface_hub jiwer
"$V/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("CharlesNi/Multilingual-NVASR")
print("nvasr at", p)
PY
echo NVASR_SETUP_DONE
