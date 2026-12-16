#!/usr/bin/env bash
set -euo pipefail

expected_host=${1:?Pass the allocated compute node}
expected_job=${2:?Pass the active allocation job ID}
mode=${3:-}
if [[ -n $mode && $mode != --combined-only ]]; then
    echo "Usage: bash slurm/smoke_in_allocation.sh NODE JOB_ID [--combined-only]" >&2
    exit 2
fi
[[ $expected_job =~ ^[0-9]+$ ]]
if [[ $(hostname -s) != "$expected_host" || ${SLURM_JOB_ID:-} != "$expected_job" ]]; then
    echo "Expected $expected_host inside Slurm job $expected_job" >&2
    exit 1
fi
cgroup=$(awk -F: '$2=="memory"{print $3}' /proc/self/cgroup)
if [[ $cgroup != */job_"$expected_job"/step_* ]]; then
    echo "No confirmed memory cgroup for this allocation" >&2
    exit 1
fi
job_memory=/sys/fs/cgroup/memory${cgroup%%/step_*}
session_memory=/sys/fs/cgroup/memory${cgroup%/task_*}
limit=$(< "$job_memory/memory.limit_in_bytes")
gib=$((1024 * 1024 * 1024))
if (( limit < 16 * gib || limit > 1024 * gib )); then
    echo "Expected a readable allocation limit of at least 16 GiB" >&2
    exit 1
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
module load "${PIPELINE_PYTHON_MODULE:-python3/3.12.4_anaconda2024.06-1_libmamba}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
config=scripts/full_dataset/smoke.json
outdir=$(python - "$config" <<'PY'
import os
import sys
from pathlib import Path

from scripts.full_dataset.common import load_config

cfg = load_config(Path(sys.argv[1]))
production = load_config(Path("scripts/full_dataset/config.json"))
affinity = len(os.sched_getaffinity(0))
assert 2 <= affinity
assert cfg["workers"] == cfg["threads_per_worker"] == 1 and cfg["combined_threads"] <= 2
assert cfg["simulation_limit"] is not None and cfg["simulation_limit"] * len(cfg["geometries"]) <= 24
for key in ("output_dir", "scratch_dir"):
    smoke = Path(cfg[key])
    for other in ("output_dir", "scratch_dir", "legacy_dyn20"):
        original = Path(production[other])
        assert not (smoke == original or smoke in original.parents or original in smoke.parents), smoke
print(cfg["output_dir"])
PY
)
mkdir -p "$outdir/run_logs"
log=$(mktemp -d "$outdir/run_logs/job-$expected_job.XXXXXXXX")
export MPLCONFIGDIR="$log/matplotlib"
printf 'host=%s job=%s cgroup=%s limit_bytes=%s log=%s\n' "$expected_host" "$expected_job" "$job_memory" "$limit" "$log"
python -c 'import os, sys, numpy, scipy, sklearn, matplotlib, joblib
print(sys.version.split()[0], "NumPy", numpy.__version__, "SciPy", scipy.__version__,
      "scikit-learn", sklearn.__version__, "Matplotlib", matplotlib.__version__, "joblib", joblib.__version__)
print("CPU affinity", sorted(os.sched_getaffinity(0)))'
printf 'time\tphase\tjob_charged_bytes\tjob_inactive_file_bytes\tjob_rss_bytes\tsession_charged_bytes\tjob_memory_failcnt\n' > "$log/memory.tsv"

sample_memory() {
    charged=$(< "$job_memory/memory.usage_in_bytes")
    read -r inactive rss < <(awk '
        $1 == "total_inactive_file" { inactive = $2 }
        $1 == "total_rss" { rss = $2 }
        END { print inactive, rss }' "$job_memory/memory.stat")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$charged" "$inactive" "$rss" \
        "$(< "$session_memory/memory.usage_in_bytes")" "$(< "$job_memory/memory.failcnt")" >> "$log/memory.tsv"
}

pid=
stop_smoke() {
    if [[ -n $pid ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
}
trap 'stop_smoke; exit 1' HUP INT TERM

run_phase() {
    local name=$1 required=$2
    shift 2
    sample_memory "$name"
    local headroom=$((limit - charged + inactive))
    printf '%s %s start, usable headroom %.2f GiB\n' "$(date -Is)" "$name" "$(awk -v b="$headroom" -v g="$gib" 'BEGIN {print b/g}')"
    if ((headroom < required * gib)); then
        echo "Insufficient allocation headroom for $name; see $log/memory.tsv" >&2
        return 1
    fi
    setsid /usr/bin/time -v -o "$log/$name.time" "$@" > "$log/$name.log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        sleep 2
        sample_memory "$name"
        if ((limit - charged + inactive < 3 * gib / 2)); then
            echo "Stopping smoke process $name to reserve memory for the existing job" >&2
            stop_smoke
            return 1
        fi
    done
    local status=0
    wait "$pid" || status=$?
    pid=
    tail -n 12 "$log/$name.log"
    if ((status != 0)); then
        echo "$name exited $status; see $log" >&2
        return "$status"
    fi
    awk '/Elapsed \(wall clock\)|Maximum resident set size/' "$log/$name.time"
}

if [[ $mode != --combined-only ]]; then
    geometries=$(python -m scripts.full_dataset.run_geometry --config "$config" --list-geometries)
    read -r -a geometry <<< "$geometries"
    for dyn in "${geometry[@]}"; do
        run_phase "dyn$dyn" 4 python -m scripts.full_dataset.run_geometry --config "$config" --dyn "$dyn"
    done
fi
run_phase combined 9 python -m scripts.full_dataset.run_combined --config "$config"
printf 'Smoke test complete. Logs and resource samples are in %s\n' "$log"
