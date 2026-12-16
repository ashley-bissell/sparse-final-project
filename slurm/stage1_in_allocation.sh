#!/usr/bin/env bash
set -euo pipefail

node=${1:?Pass the allocated compute node}
job=${2:?Pass the existing Slurm job ID}
expires=${3:?Pass the allocation expiration with time zone}
logs=${4:?Pass the run log directory}
if [[ $(hostname -s) != "$node" || ${SLURM_JOB_ID:-} != "$job" || ! $job =~ ^[0-9]+$ ]]; then
    echo "Expected the existing Slurm job $job on $node" >&2
    exit 1
fi
end_epoch=$(date -d "$expires" +%s)
dispatch_epoch=$((end_epoch - 3600))
hard_epoch=$((end_epoch - 900))
now=$(date +%s)
if ((now >= dispatch_epoch)); then
    echo "The allocation is within its one-hour dispatch reserve" >&2
    exit 75
fi
dispatch_deadline=$(date -d "@$dispatch_epoch" --iso-8601=seconds)
hard_deadline=$(date -d "@$hard_epoch" --iso-8601=seconds)
cgroup=$(awk -F: '$2=="memory"{print $3}' /proc/self/cgroup)
if [[ $cgroup != */job_"$job"/step_* ]]; then
    echo "Unable to verify membership in the memory cgroup for job $job" >&2
    exit 1
fi
memory=/sys/fs/cgroup/memory${cgroup%%/step_*}
session_memory=/sys/fs/cgroup/memory${cgroup%/task_*}
limit=$(< "$memory/memory.limit_in_bytes")
gib=$((1024 * 1024 * 1024))
if ((limit != 16 * gib)); then
    echo "Expected the authorized 16 GiB memory limit, got $limit bytes" >&2
    exit 1
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
module load "${PIPELINE_PYTHON_MODULE:-python3/3.12.4_anaconda2024.06-1_libmamba}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$logs/matplotlib"
settings=$(python - "$logs" <<'PY'
import os
import sys
from pathlib import Path

from scripts.full_dataset.common import HERE, load_config, write_json

logs = Path(sys.argv[1]).resolve(strict=True)
cfg = load_config(HERE / "config.json")
smoke = load_config(HERE / "smoke.json")
if len(os.sched_getaffinity(0)) != 4:
    raise SystemExit("Expected exactly four allocated CPUs")
for path in (Path(cfg["output_dir"]), Path(cfg["scratch_dir"])):
    for other in (Path(smoke["output_dir"]), Path(smoke["scratch_dir"]), Path(cfg["legacy_dyn20"])):
        if path == other or path in other.parents or other in path.parents:
            raise SystemExit(f"Production path overlaps an existing data or smoke path: {path}")
if logs.parent != Path(cfg["output_dir"]) / "stage1_runs":
    raise SystemExit(f"Unexpected Stage 1 log directory: {logs}")
cfg.update(workers=2, threads_per_worker=1)
write_json(logs / "effective_config.json", cfg)
print(cfg["output_dir"])
print(*[dyn for dyn in cfg["geometries"] if dyn != 20])
PY
)
output=${settings%%$'\n'*}
read -r -a geometries <<< "${settings#*$'\n'}"
exec 9>"$output/.sequential-stage1.lock"
if ! flock --nonblock 9; then
    echo "A sequential Stage 1 run already holds $output/.sequential-stage1.lock" >&2
    exit 1
fi
printf '%s Stage 1 on %s in job %s. Geometry order %s.\n' "$(date -Is)" "$node" "$job" "${geometries[*]}"
printf 'Dispatch cutoff %s. Hard stop %s. Allocation expiration %s.\n' "$dispatch_deadline" "$hard_deadline" "$expires"
printf 'Limits: 4 CPUs and 16 GiB shared, two single-threaded workers. Effective config %s\n' "$logs/effective_config.json"
printf 'time\tdyn\tjob_charged_bytes\tjob_inactive_file_bytes\tjob_rss_bytes\tsession_charged_bytes\tjob_memory_failcnt\n' > "$logs/memory.tsv"
printf 'time\tdyn\tstatus\texit_code\n' > "$logs/geometry_status.tsv"
stop_file="$logs/STOP"
child=
failure_count=0
initial_failcnt=$(< "$memory/memory.failcnt")

sample_memory() {
    charged=$(< "$memory/memory.usage_in_bytes")
    read -r inactive rss < <(awk '
        $1 == "total_inactive_file" { inactive = $2 }
        $1 == "total_rss" { rss = $2 }
        END { print inactive, rss }' "$memory/memory.stat")
    failcnt=$(< "$memory/memory.failcnt")
    headroom=$((limit - charged + inactive))
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$charged" "$inactive" "$rss" \
        "$(< "$session_memory/memory.usage_in_bytes")" "$failcnt" >> "$logs/memory.tsv"
}

terminate_geometry() {
    if [[ -n $child ]]; then
        kill -TERM -- "-$child" 2>/dev/null || true
        for _ in {1..5}; do
            if ! kill -0 -- "-$child" 2>/dev/null; then break; fi
            sleep 1
        done
        if kill -0 -- "-$child" 2>/dev/null; then
            kill -KILL -- "-$child" 2>/dev/null || true
        fi
        wait "$child" 2>/dev/null || true
    fi
}
trap 'terminate_geometry; exit 75' HUP INT TERM

geometry_status() {
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" >> "$logs/geometry_status.tsv"
}

for dyn in "${geometries[@]}"; do
    sample_memory "$dyn"
    if [[ -e $stop_file ]] || (( $(date +%s) >= dispatch_epoch || headroom < 6 * gib )); then
        printf '%s Stage 1 paused before dyn%s. Available headroom %s bytes.\n' "$(date -Is)" "$dyn" "$headroom"
        geometry_status "$dyn" paused_before_start 75
        exit 75
    fi
    printf '%s Starting dyn%s with %s bytes of available headroom.\n' "$(date -Is)" "$dyn" "$headroom"
    geometry_status "$dyn" running 0
    setsid /usr/bin/time -v -o "$logs/dyn$dyn.time" \
        python -m scripts.full_dataset.run_geometry --config "$logs/effective_config.json" --dyn "$dyn" \
        --stop-at "$dispatch_deadline" --stop-file "$stop_file" &
    child=$!
    while kill -0 "$child" 2>/dev/null; do
        sleep 8
        sample_memory "$dyn"
        if (( $(date +%s) >= hard_epoch || headroom < 3 * gib / 2 )); then
            printf '%s Stopping dyn%s process group for walltime or allocation memory. Existing case checkpoints are available.\n' \
                "$(date -Is)" "$dyn"
            terminate_geometry
            geometry_status "$dyn" safety_stop 75
            exit 75
        fi
        if ((headroom < 3 * gib || failcnt > initial_failcnt)) && [[ ! -e $stop_file ]]; then
            printf '%s Requested a checkpoint pause at the next case boundary for allocation memory.\n' "$(date -Is)"
            touch "$stop_file"
        fi
    done
    result=0
    wait "$child" || result=$?
    child=
    if [[ -s "$logs/dyn$dyn.time" ]]; then
        awk '/Elapsed \(wall clock\)|Maximum resident set size/' "$logs/dyn$dyn.time"
    fi
    case "$result" in
        0) geometry_status "$dyn" complete 0 ;;
        75) geometry_status "$dyn" paused 75; exit 75 ;;
        *) geometry_status "$dyn" failed "$result"; failure_count=$((failure_count + 1)) ;;
    esac
done
printf '%s Sequential Stage 1 finished with %s geometry-level failures.\n' "$(date -Is)" "$failure_count"
((failure_count == 0))
