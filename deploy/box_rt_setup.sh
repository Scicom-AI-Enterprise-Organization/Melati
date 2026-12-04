#!/bin/bash
# The round trip's two environments (roundtrip/README.md):
#   .venv-codec  NeuCodec (its pinned torch 2.7) to turn audio into speech tokens and back
#   .venv-rt     torch 2.8, transformers 4.57.1, Liger and flash attention from the kernels hub: both fine-tunes,
#                TTS generation and the scoring
#
#   bash deploy/box_rt_setup.sh
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export UV_HTTP_TIMEOUT=300
IDX=()
[ -n "${PIP_MIRROR:-}" ] && IDX=(--index-url "$PIP_MIRROR")

C=$MELATI_ROOT/.venv-codec
[ -x "$C/bin/python" ] || uv venv -q -p 3.12 "$C"
uv pip install -q -p "$C/bin/python" "${IDX[@]}" torch==2.7.0 torchaudio==2.7.0 torchao==0.12.0 torchtune==0.3.1 \
    vector-quantize-pytorch==1.17.8 local_attention==1.11.1 "transformers==4.57.1" huggingface_hub soundfile \
    soxr pyarrow numpy einops
uv pip install -q -p "$C/bin/python" "${IDX[@]}" neucodec==0.0.4 --no-deps
"$C/bin/python" -c "import neucodec, torch; print('codec', torch.__version__)"

R=$MELATI_ROOT/.venv-rt
[ -x "$R/bin/python" ] || uv venv -q -p 3.12 "$R"
uv pip install -q -p "$R/bin/python" "${IDX[@]}" torch==2.8.0 "transformers==4.57.1" accelerate liger-kernel==0.8.0 \
    kernels soundfile soxr pyarrow numpy jiwer huggingface_hub
"$R/bin/python" -c "import torch, transformers, liger_kernel, kernels; print('rt', torch.__version__, transformers.__version__)"
echo RT_SETUP_DONE
