#!/bin/bash
# The tag-writing Whisper of the round trip (roundtrip/README.md) as a Hub repository: its card drawn from the result
# files, the weights staged with a generation config that lets tags be written, the card's own snippet run on
# recorded test rows before the upload and again from the Hub in an empty cache. Private until PUBLIC=1.
#
#   GPU=0 bash deploy/box_rt_release_stt.sh                  stage, check, upload (private), check from the Hub
#   GPU=0 PUBLIC=1 bash deploy/box_rt_release_stt.sh         the same, then open the repository
#
# RT: the round folder (test rows and pcm/), CKPT: the checkpoint, RESULTS: a copy of this repo's results/ (the
# code sync leaves results/ out), RATE_MB: the upload's ceiling in MB a second, MESSAGE: the Hub commit's,
# TIMESTAMPS=1: the checks also ask for timestamps (a version trained to write them).
# CARD: the card's module (roundtrip.expr_card with REPO=Scicom-intl/Expressive-Tags-Whisper-Large-V3 and STAGE=expr_whisper
# for the model continued on expressive sets, a repository of its own).
set -euo pipefail   # a failed check stops the upload, though grep filters its output
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$MELATI_REPO"
D=$MELATI_DATA
RT=${RT:-$D/roundtrip6}
CKPT=${CKPT:-$RT/stt/final}
REPO=${REPO:-Scicom-intl/Melati-Tags-Whisper-Large-V3}
RES=${RESULTS:-$D/results}
CARD=${CARD:-roundtrip.stt_card}
S=$D/release/${STAGE:-tags_whisper}
export HF_HOME=$D/hf HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
export CUDA_VISIBLE_DEVICES=${GPU:-0}
unset HF_HUB_OFFLINE
P=$MELATI_ROOT/.venv-rt/bin/python
rm -rf "$S" "${S}_card" "${S}_cache"
"$MELATI_ROOT/.venv-melati/bin/python" -m "$CARD" --results "$RES" --out "${S}_card" --repo "$REPO"
"$P" -m roundtrip.stt_release build --ckpt "$CKPT" --card "${S}_card" --results "$RES/roundtrip" --out "$S" --card-module "$CARD"
"$P" -m roundtrip.stt_release check --model "$S" --rt "$RT" --out "${S}_check_local.json" ${TIMESTAMPS:+--timestamps} 2>&1 | grep -v -i -E "warn|deprecat"
"$P" -m roundtrip.stt_release push --out "$S" --repo "$REPO" ${RATE_MB:+--rate-mb $RATE_MB} ${MESSAGE:+--message "$MESSAGE"}
HF_HOME=${S}_cache "$P" -m roundtrip.stt_release check --model "$REPO" --rt "$RT" --out "${S}_check_hub.json" ${TIMESTAMPS:+--timestamps} 2>&1 \
    | grep -v -i -E "warn|deprecat"
rm -rf "${S}_cache"
[ "${PUBLIC:-0}" = 1 ] || { echo "STT_RELEASE_PRIVATE: PUBLIC=1 opens $REPO"; exit 0; }
"$P" -m roundtrip.stt_release public --repo "$REPO"
code=$(curl -s -o /dev/null -w '%{http_code}' "https://huggingface.co/api/models/$REPO")   # without a token
[ "$code" = 200 ] || { echo "NOT_PUBLIC $code"; exit 1; }
echo STT_RELEASE_DONE
