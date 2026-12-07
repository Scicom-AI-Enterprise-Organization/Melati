#!/bin/bash
# Is the published dataset good? Fetch Scicom-intl/Melati at a revision (its parquet shards, 50.6 GiB at 108 shards,
# into $MELATI_DATA/release_check; removed again at the end unless KEEP=1) and run every release check on it:
#
#   columns only   release_consistency (each row against its own annotation, the card against the rows),
#                  release_audit (rows that are wrong rather than noisy), release_labels, release_squeezed,
#                  check_hf_dataset (the shards as `datasets` loads them, and the repo streamed as a user would)
#   the audio      release_audio_check (the clips decode as their rows say; Melati's ASR model on a released clip
#                  writes the row's text; stock whisper-large-v3 against the text), release_pairing (a clip carries its
#                  own transcript, not a neighbour's), release_text_check (every row the columns make suspect and
#                  3000 of the rest heard again: whose text is not what its clip says, and whether the ASR server
#                  gives each of many requests its own answer), release_speakers (one voice an id), release_listen
#                  (the page to judge the tags by ear)
#
# Four replicas of the ASR server are started on the GPU for the audio checks and stopped at the end, whatever
# happened; the checks send each ONE request at a time, since the fault they look for is answers exchanged between
# requests in flight together. Every check writes $MELATI_DATA/release_check/out/<name>.log; a check that fails does
# not stop the others. About an hour, most of it release_text_check.
#
#   bash deploy/box_release_check.sh <GPU> [revision, default main]
#
# HF_DIR=<folder> checks a copy that is already on the box (its data/, README.md, stats.json, export_config.json):
# nothing is fetched and nothing is removed. NAME=<folder name> keeps a second check's output apart from the first's.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$MELATI_REPO"
GPU=${1:?a GPU for the ASR server and stock Whisper}
REV=${2:-main}
V=$MELATI_ROOT/.venv-melati/bin
D=$MELATI_DATA/${NAME:-release_check}
HF=${HF_DIR:-$D/hf}
OUT=$D/out
URLS=(http://127.0.0.1:18100 http://127.0.0.1:18101 http://127.0.0.1:18102 http://127.0.0.1:18103)
# plain parallel streams: with hf_transfer on, `hf download` fetches one file at a time and can hang at the end of each
export HF_HOME=$MELATI_DATA/hf HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p "$OUT"
"$V/python" - <<'PY'
import aiohttp, datasets, onnxruntime, pyarrow, scipy, sklearn, soundfile, torch, torchaudio, transformers  # noqa: E401,F401
print("[check] the environment has what the checks import", flush=True)
PY
echo "[check] the dataset viewer: $(curl -s --max-time 30 'https://datasets-server.huggingface.co/is-valid?dataset=Scicom-intl/Melati' || echo unreachable)"
fetch() {
    "$V/hf" download Scicom-intl/Melati --repo-type dataset --revision "$REV" --local-dir "$HF" --max-workers 16 \
        --include "data/*.parquet" 2>&1 | tail -1
}
if [ -z "${HF_DIR:-}" ]; then
    "$V/hf" download Scicom-intl/Melati README.md stats.json export_config.json --repo-type dataset --revision "$REV" \
        --local-dir "$HF" 2>&1 | tail -1
    fetch
    # a shard that an interrupted download left with the wrong bytes is fetched again, once
    "$V/python" scripts/hf_local_check.py --repo Scicom-intl/Melati --type dataset --revision "$REV" --dir "$HF" --delete \
        || { fetch; "$V/python" scripts/hf_local_check.py --repo Scicom-intl/Melati --type dataset --revision "$REV" --dir "$HF"; }
fi
echo "[check] $(ls "$HF/data" | wc -l) shards, $(du -sh "$HF/data" | cut -f1), revision $REV"

run() {                                         # run <name> <command...>: its output to a log, its verdict to this one
    local name=$1 t0=$SECONDS
    shift
    if "$@" > "$OUT/$name.log" 2>&1; then echo "[check] $name: ran ($((SECONDS - t0)) s)"
    else echo "[check] $name: FAILED ($((SECONDS - t0)) s), see $OUT/$name.log"; fi
}

# the checks that read columns alone, side by side, while the ASR server loads
run release_consistency "$V/python" scripts/release_consistency.py --hf "$HF" --out "$OUT/release_consistency.json" &
run release_audit "$V/python" scripts/release_audit.py --hf "$HF" --out "$OUT/release_audit.json" &
run release_labels "$V/python" scripts/release_labels.py --hf "$HF" &
run release_squeezed "$V/python" scripts/release_squeezed.py --hf "$HF" &
run check_hf_dataset_shards "$V/python" scripts/check_hf_dataset.py --data "$HF/data" &
run check_hf_dataset_repo "$V/python" scripts/check_hf_dataset.py --repo Scicom-intl/Melati &
run release_speakers "$V/python" scripts/release_speakers.py --hf "$HF" --out "$OUT/release_speakers.json" &
run release_listen "$V/python" scripts/release_listen.py --hf "$HF" --revision "$REV" --out "$D/listen" &

"$V/python" - "$D" "$GPU" <<'PY'
import json, sys
from pathlib import Path
d, gpu = Path(sys.argv[1]), int(sys.argv[2])
c = json.loads(Path("serve/cluster.json").read_text())
c["services"] = {"asr": dict(c["services"]["asr"], replicas=[[gpu]] * 4)}
c["run_dir"], c["endpoints"] = f"{d}/serve", f"{d}/serve/endpoints.json"
(d / "cluster.json").write_text(json.dumps(c, indent=1))
PY
down() {
    "$V/python" serve/launch.py down --config "$D/cluster.json" || true
}
trap down EXIT
"$V/python" serve/launch.py up --config "$D/cluster.json"
CUDA_VISIBLE_DEVICES=$GPU run release_audio_check "$V/python" scripts/release_audio_check.py --hf "$HF" --groups 300 \
    --urls "${URLS[@]}" --out "$OUT/release_audio_check.json"
run release_pairing "$V/python" scripts/release_pairing.py --hf "$HF" --random 40 --per 12 --urls "${URLS[@]}"
CUDA_VISIBLE_DEVICES=$GPU run release_text_check "$V/python" scripts/release_text_check.py --hf "$HF" --probe 800 \
    --stock --urls "${URLS[@]}" --out "$OUT/release_text_check.json"
wait
[ "${KEEP:-0}" = 1 ] || [ -n "${HF_DIR:-}" ] || rm -rf "$HF"
echo RELEASE_CHECK_DONE
