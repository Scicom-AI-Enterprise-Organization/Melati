#!/bin/bash
# A small release cut from a larger one that is already on this box: the recordings whose sounds are most varied
# (scripts/release_variety.py), re-packed without the rows the text check found wrong and with the export's later
# fixes (scripts/repack_release.py), its card written, and checked the way a full release is (every row against its
# own annotation, the card against the rows, the loader). PUBLISH=1 then sends it in one commit that also removes the
# shards it replaces (they stay in the repo's history) and reads the repo back.
#
#   bash deploy/box_release_sample.sh                              # pick, re-pack, card, checks: publishes nothing
#   RESUME=1 PUBLISH=1 MSG='what changed' bash deploy/box_release_sample.sh
#
# D is deploy/box_release_check.sh's folder: hf/ the release as downloaded, out/release_text_check.json its text check.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO=${REPO:-Scicom-intl/Melati}
N=${N:-320}                                       # recordings: five shards of 64
D=${D:-$MELATI_DATA/release_check}
S=$D/sample
cd "$MELATI_REPO"
export HF_HOME=$MELATI_DATA/hf HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONPATH=$MELATI_REPO
M=$MELATI_ROOT/.venv-melati/bin/python
mkdir -p "$S"
if [ "${RESUME:-0}" != 1 ]; then                   # RESUME=1: the shards are packed, carry on from the card
    $M scripts/release_variety.py --hf "$D/hf" --recordings "$N" --drop-ids "$D/out/release_text_check.json" \
        --cache "$S/variety_scan.json" --out "$S/selection.json" | grep -v "shards, "
    rm -rf "$S/hf"
    $M scripts/repack_release.py --hf "$D/hf" --out "$S/hf" --selection "$S/selection.json" \
        --text-check "$D/out/release_text_check.json" --workers "${WORKERS:-5}"
fi
$M scripts/dataset_card.py --hf "$S/hf" --repo "$REPO"
$M scripts/release_consistency.py --hf "$S/hf" --out "$S/release_consistency.json" > "$S/release_consistency.log" 2>&1 || true
grep -E "^(CONSISTENT|NOT_CONSISTENT)" "$S/release_consistency.log"
grep -q "^CONSISTENT" "$S/release_consistency.log"
$M scripts/release_audit.py --hf "$S/hf" --out "$S/release_audit.json" > "$S/release_audit.log" 2>&1 || true
tail -3 "$S/release_audit.log"
$M scripts/check_hf_dataset.py --data "$S/hf/data" --rows 1000 > "$S/check_local.log" 2>&1 || true
tail -2 "$S/check_local.log"; grep -q CHECK_OK "$S/check_local.log"
if [ "${PUBLISH:-0}" = 1 ]; then
    $M scripts/hf_dataset_upload.py --folder "$S/hf" --repo "$REPO" --one-commit --prune \
        --message "${MSG:-A sample of $N recordings, chosen for the variety of their sounds}" > "$S/upload.log" 2>&1
    tail -2 "$S/upload.log"
    $M scripts/check_hf_dataset.py --repo "$REPO" --rows 300 > "$S/check_repo.log" 2>&1 || true
    tail -2 "$S/check_repo.log"; grep -q CHECK_OK "$S/check_repo.log"
fi
echo RELEASE_SAMPLE_DONE
