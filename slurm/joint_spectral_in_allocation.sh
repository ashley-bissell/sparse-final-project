#!/usr/bin/env bash
set -euo pipefail

node=${1:?Pass the compute node}
job=${2:?Pass the existing Slurm job ID}
deadline=${3:?Pass the stop time with UTC offset}
logdir=${4:?Pass the output log directory}
shift 4
if [[ $(hostname -s) != "$node" || ${SLURM_JOB_ID:-} != "$job" || ! $job =~ ^[0-9]+$ ]]; then
    echo "Expected existing Slurm job $job on $node" >&2
    exit 1
fi
cgroup=$(awk -F: '$2=="memory"{print $3}' /proc/self/cgroup)
[[ $cgroup == */job_"$job"/step_* ]]
memory=/sys/fs/cgroup/memory${cgroup%%/step_*}
limit=$(< "$memory/memory.limit_in_bytes")
gib=$((1024 * 1024 * 1024))
[[ $limit == $((16 * gib)) ]]
epoch=$(date -d "$deadline" +%s)
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
module load python3/3.12.4_anaconda2024.06-1_libmamba
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR="$logdir/matplotlib"
if [[ $(python -c 'import os; print(len(os.sched_getaffinity(0)))') != 4 ]]; then
    echo "Expected four allocated CPUs" >&2
    exit 1
fi
mkdir -p "$logdir"
printf 'time\tcharged_bytes\tinactive_file_bytes\trss_bytes\tmemory_failcnt\n' > "$logdir/memory.tsv"
sample() {
    charged=$(< "$memory/memory.usage_in_bytes")
    read -r inactive rss < <(awk '
        $1 == "total_inactive_file" { inactive = $2 }
        $1 == "total_rss" { rss = $2 }
        END { print inactive, rss }' "$memory/memory.stat")
    failcnt=$(< "$memory/memory.failcnt")
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$charged" "$inactive" "$rss" "$failcnt" >> "$logdir/memory.tsv"
}
sample
if (( $(date +%s) >= epoch || limit - charged + inactive < 4 * gib )); then
    echo "Insufficient time or memory to start combined analysis" >&2
    exit 75
fi
initial_failcnt=$failcnt
echo "Started on $node in job $job at $(date -Is) with $((limit - charged + inactive)) bytes usable. Stop time $deadline."
setsid /usr/bin/time -v -o "$logdir/elapsed.time" "$@" &
child=$!
stop() {
    kill -TERM -- "-$child" 2>/dev/null || true
    for _ in {1..5}; do
        if ! kill -0 -- "-$child" 2>/dev/null; then break; fi
        sleep 1
    done
    if kill -0 -- "-$child" 2>/dev/null; then kill -KILL -- "-$child" 2>/dev/null || true; fi
    wait "$child" 2>/dev/null || true
}
trap 'stop; exit 75' HUP INT TERM
while kill -0 "$child" 2>/dev/null; do
    sleep 3
    sample
    if (( $(date +%s) >= epoch || limit - charged + inactive < 3 * gib / 2 || failcnt > initial_failcnt )); then
        echo "Stopping at $(date -Is) for the allocation time or memory reserve" >&2
        stop
        exit 75
    fi
done
status=0
wait "$child" || status=$?
echo "Finished at $(date -Is), exit status $status"
exit "$status"
