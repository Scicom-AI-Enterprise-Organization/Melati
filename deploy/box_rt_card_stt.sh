#!/bin/bash
# A new card for the tag-writing Whisper that is already on the Hub: the card and its charts drawn again from the
# result files, the card's second snippet (the temperature fallback) run through the published repository, then the
# card, the charts and the result files sent in one commit. The weights are not touched.
#
#   GPU=0 bash deploy/box_rt_card_stt.sh
#
# RESULTS: a copy of this repo's results/ (the code sync leaves results/ out), RATE_MB: the upload's ceiling.
set -eu
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$MELATI_REPO"
D=$MELATI_DATA
REPO=${REPO:-Scicom-intl/Melati-Tags-Whisper-Large-V3}
RES=${RESULTS:-$D/results}
S=$D/release/tags_whisper
export HF_HOME=$D/hf HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
export CUDA_VISIBLE_DEVICES=${GPU:-0}
unset HF_HUB_OFFLINE
P=$MELATI_ROOT/.venv-rt/bin/python
rm -rf "${S}_card"
"$MELATI_ROOT/.venv-melati/bin/python" -m roundtrip.stt_card --results "$RES" --out "${S}_card" --repo "$REPO"
"$P" -m roundtrip.stt_release fallback --model "$REPO" --out "${S}_fallback.json" 2>&1 | grep -v -i -E "warn|deprecat"
"$P" -m roundtrip.stt_release card --card "${S}_card" --results "$RES/roundtrip" --repo "$REPO" ${RATE_MB:+--rate-mb $RATE_MB}
echo STT_CARD_DONE
