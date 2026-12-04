#!/bin/bash
# What deploy/box_conv_sample.sh packed, checked and counted: every conversation row against its annotation and the
# segment rows it names, the shards read back, the card and its charts, the same recordings under other export
# settings (no audio is cut for those), one aggregate file for results/, and a page of rows to check by ear.
# Nothing is uploaded.
#
#   bash deploy/box_conv_report.sh             # D (default $MELATI_DATA/conv): work/, hf/, sources.jsonl, timing.jsonl
#   NAME=full D=... bash deploy/box_conv_report.sh   # results/conversations/<NAME>.json (default sample)
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$MELATI_REPO"
D=${D:-$MELATI_DATA/conv}
export HF_HOME=$MELATI_DATA/hf PYTHONPATH=$MELATI_REPO
M=$MELATI_ROOT/.venv-melati/bin/python
L=$D/logs; P=$D/peek
mkdir -p "$L" "$P"
[ -s "$D/hf/stats.json" ] || { echo "no shards under $D/hf"; echo CONV_REPORT_FAILED; exit 1; }
$M scripts/check_conversations.py --hf "$D/hf" --audio "${AUDIO:-300}" > "$L/check_conversations.log" 2>&1 || true
tail -3 "$L/check_conversations.log"
$M scripts/check_hf_dataset.py --data "$D/hf/data" --rows 300 > "$L/check_hf.log" 2>&1 || true
tail -2 "$L/check_hf.log"
if [ -d "$MELATI_DATA/results" ]; then                 # the card prints model numbers from results/
    $M scripts/dataset_card.py --hf "$D/hf" > "$L/card.log" 2>&1 || tail -3 "$L/card.log"
fi
peek() {                                                # name, then the settings that differ
    local name=$1; shift
    $M scripts/conv_peek.py --work "$D/work" --sources "$D/sources.jsonl" --out "$P/$name.json" --set "$@" > "$L/peek_$name.log" 2>&1 \
        || { tail -3 "$L/peek_$name.log"; return 1; }
    echo "  $name: $(grep -m1 '"rows"' "$P/$name.json") $(grep -m1 '"hours"' "$P/$name.json")"
}
peek pause3 conv_max_pause_s=3.0 &
peek pause1 conv_max_pause_s=1.0 &
peek pause2 conv_max_pause_s=2.0 &
peek pause5 conv_max_pause_s=5.0 &
peek no_overlap conv_overlap=false &
peek unwritten1 conv_max_unwritten_s=1.0 &
peek min30 conv_min_s=30.0 &
wait
$M scripts/conv_summary.py --hf "$D/hf" --timing "$D/timing.jsonl" --peek "$P"/*.json \
    --out "$MELATI_DATA/results/conversations/${NAME:-sample}.json" || { echo CONV_REPORT_FAILED; exit 1; }
$M scripts/conv_listen.py --hf "$D/hf" --out "$D/listen.html" --rows "${LISTEN:-60}" > "$L/listen.log" 2>&1 || tail -3 "$L/listen.log"
grep -q CONVERSATIONS_OK "$L/check_conversations.log" && echo CONV_REPORT_DONE || echo CONV_REPORT_FAILED
