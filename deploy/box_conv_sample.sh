#!/bin/bash
# A set of recordings through every stage and into shards of both kinds of row, segments and conversations, on the
# GPUs named: the cluster configs cut to those GPUs, the stages (the conv stage among them), the vocal sounds'
# AudioSet pass, the shards with their statistics, and the clusters down again whatever happened. Nothing is
# uploaded.
#
#   GPUS="1 3 4" LIST=<selection.json or a file of recording ids> bash deploy/box_conv_sample.sh
#   D=$MELATI_DATA/pilot STAGES="conv" PACK=0 GPUS=3 bash deploy/box_conv_sample.sh     # one stage over a work folder
#
# D (default $MELATI_DATA/conv) holds sources.jsonl, work/, hf/, serve/ and logs/. Without a sources.jsonl there it
# is written from the podcast source list (deploy/box_fetch_podcast.sh) and LIST: a JSON file with a `recordings`
# list (scripts/release_variety.py's selection) or one recording id a line. Read the GPUs' state first: the
# services keep the memory settings of serve/cluster.json, and a replica is placed only where the GPU's estimated
# load stays under BUDGET_GIB (default 124), so fewer GPUs means fewer replicas, not fuller GPUs. SCALE=2 allows
# twice the configs' replica count of each service, for a box of eight free GPUs; the budget still decides.
# SOURCE names the source in every row (build_hf_dataset.py --source; default the podcasts).
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$MELATI_REPO"
# a box whose soft limit is 1,024 open files runs out at 48 recordings in flight ("Too many open files")
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
read -r -a G <<< "${GPUS:?GPUS: the GPUs to serve on, e.g. \"1 3 4\"}"
D=${D:-$MELATI_DATA/conv}
STAGES=${STAGES:-front diar seg asr align quality tag sounds fill conv}
PASSES=${PASSES:-3}; REC=${REC:-24}; CPUW=${CPUW:-24}
export HF_HOME=$MELATI_DATA/hf HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=$MELATI_REPO
M=$MELATI_ROOT/.venv-melati/bin/python
L=$D/logs
mkdir -p "$L" "$D/work"
if [ ! -s "$D/sources.jsonl" ]; then
    $M - "$MELATI_DATA/podcast/sources.jsonl" "${LIST:?LIST: which recordings}" "$D/sources.jsonl" <<'PY' || exit 1
import json, sys
src, lst, out = sys.argv[1:]
text = open(lst).read()
want = json.loads(text)["recordings"] if text.lstrip().startswith("{") else text.split()
want = [w["id"] if isinstance(w, dict) else w for w in want]
have = {r["id"]: r for r in map(json.loads, open(src))}
missing = [w for w in want if w not in have]
assert not missing, f"{len(missing)} of {len(want)} recordings are not in the source list: {missing[:3]}"
with open(out, "w") as f:
    for w in want:
        f.write(json.dumps(have[w], ensure_ascii=False) + "\n")
print(f"{len(want)} recordings, {sum(have[w]['bytes'] for w in want) / 1e9:.1f} GB of source audio")
PY
fi
$M - "$D" "${BUDGET_GIB:-124}" "${SCALE:-1}" "${G[@]}" <<'PY' || exit 1
import json, sys
from pathlib import Path
# What a replica holds after an hour of work, in GiB (read off the GPUs on a run of 48 recordings at once: a server
# grows for the first hour). With every service's full replica count on four GPUs the diarization servers ran out
# of memory a quarter of an hour in, so a replica is placed only where the GPU's estimate stays under the budget,
# and left out where none does.
GIB = {"asr": 22, "diar": 58, "front": 58, "align": 26, "mos": 36, "tag": 36, "sounds": 8}
FIRST = ("front", "diar", "tag", "asr", "align", "mos", "sounds")           # who gets a second replica first
BUSY = ("front", "tag", "diar")     # these fill a GPU's time: two on one GPU halve each other while another GPU idles
d, budget, scale, gpus = Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), [int(g) for g in sys.argv[4:]]
cfg = {name: json.loads(Path(f"serve/{name}.json").read_text()) for name in ("cluster", "cluster_sounds")}
want = {svc: min(len(s["replicas"]) * scale, len(gpus)) for c in cfg.values() for svc, s in c["services"].items()}
load, put, busy = {g: 0.0 for g in gpus}, {svc: [] for svc in want}, {g: 0 for g in gpus}
try:                                                 # what a GPU already holds counts against its budget
    import subprocess
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30).stdout
    for line in q.splitlines():
        i, used = (int(v) for v in line.split(","))
        if i in load:
            load[i] = used / 1024
except (OSError, ValueError, subprocess.SubprocessError):
    pass
order = sorted(want, key=lambda v: (FIRST.index(v) if v in FIRST else len(FIRST)))
for k in range(len(gpus)):                           # a replica of every service, then a second of each, and so on
    for svc in order:
        need = GIB.get(svc, 30)
        free = [g for g in gpus if g not in put[svc] and load[g] + need <= budget]
        if k < want[svc] and free:
            g = min(free, key=lambda g: (busy[g] if svc in BUSY else 0, load[g], g))
            put[svc].append(g); load[g] += need; busy[g] += svc in BUSY
assert all(put.values()), f"no room under {budget:g} GiB a GPU for {[v for v in put if not put[v]]}"
for name, run in (("cluster", "serve"), ("cluster_sounds", "serve_sounds")):
    c = cfg[name]
    c["run_dir"], c["endpoints"] = str(d / run), str(d / run / "endpoints.json")
    for svc, s in c["services"].items():
        s["replicas"] = [[g] for g in put[svc]]
        print(f"  {svc}: GPUs {put[svc]}" + (f" ({want[svc] - len(put[svc])} left out)" if len(put[svc]) < want[svc] else ""))
    (d / f"{name}.json").write_text(json.dumps(c, indent=1))
print("  estimated GiB a GPU:", {g: round(v) for g, v in load.items()})
PY
down() {
    $M serve/launch.py down --config "$D/cluster.json" > "$L/down.log" 2>&1 || true
    $M serve/launch.py down --config "$D/cluster_sounds.json" >> "$L/down.log" 2>&1 || true
}
trap down EXIT
$M serve/launch.py up --config "$D/cluster.json" > "$L/up.log" 2>&1 || { tail -5 "$L/up.log"; echo CONV_SAMPLE_FAILED; exit 1; }
ENDPOINTS=("$D/serve/endpoints.json")
case " $STAGES " in *" sounds "*)
    $M serve/launch.py up --config "$D/cluster_sounds.json" >> "$L/up.log" 2>&1 || { tail -5 "$L/up.log"; echo CONV_SAMPLE_FAILED; exit 1; }
    ENDPOINTS+=("$D/serve_sounds/endpoints.json") ;;
esac
( while sleep 300; do $M serve/launch.py up --config "$D/cluster.json" > "$L/watchdog.log" 2>&1; done ) &
WD=$!
trap 'kill $WD 2>/dev/null; down' EXIT
LAST=$(echo "$STAGES" | awk '{print $NF}')
for pass in $(seq 1 "$PASSES"); do
    # shellcheck disable=SC2086
    $M -m melati.run --sources "$D/sources.jsonl" --work "$D/work" --stages $STAGES --endpoints "${ENDPOINTS[@]}" \
        --recordings "$REC" --cpu-workers "$CPUW" --io-workers 16 --timing "$D/timing.jsonl" \
        ${ALLOWED:+--allowed $ALLOWED} > "$L/run_pass$pass.log" 2>&1
    grep -h '^\[run\] {' "$L/run_pass$pass.log" || tail -3 "$L/run_pass$pass.log"
    left=$($M - "$D" "$LAST" <<'PY'
import json, sys
from pathlib import Path
from melati.pipeline import OUTPUT
d, last = Path(sys.argv[1]), sys.argv[2]
print(sum(not (d / "work" / json.loads(l)["id"] / OUTPUT[last]).exists() for l in open(d / "sources.jsonl")))
PY
)
    echo "pass $pass: recordings without the $LAST stage's file: $left"
    [ "$left" = 0 ] && break
done
kill $WD 2>/dev/null
if [ "${PACK:-1}" = 1 ]; then
    down                                        # the AudioSet pass takes the GPUs the servers held
    WORK=$D/work ASPASS_LOGS=$L bash deploy/box_audioset_pass.sh "${G[@]}" > "$L/aspass.log" 2>&1 || { tail -3 "$L/aspass.log"; echo CONV_SAMPLE_FAILED; exit 1; }
    tail -2 "$L/aspass.log"
    $M scripts/build_hf_dataset.py --sources "$D/sources.jsonl" --work "$D/work" --out "$D/hf" \
        --workers "${WORKERS:-16}" --final ${SOURCE:+--source "$SOURCE"} > "$L/hf_build.log" 2>&1 || { tail -5 "$L/hf_build.log"; echo CONV_SAMPLE_FAILED; exit 1; }
    grep '^\[hf\]' "$L/hf_build.log" | tail -3
fi
echo CONV_SAMPLE_DONE
