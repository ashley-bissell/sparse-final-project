#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash slurm/submit_pipeline.sh (--dry-run|--submit) [--stage2-only] [config.json]
Overrides: PIPELINE_PARTITION PIPELINE_ACCOUNT GEOMETRY_CONCURRENCY
           GEOMETRY_MEM GEOMETRY_TIME COMBINED_MEM COMBINED_TIME PIPELINE_LOG_DIR
           PIPELINE_PYTHON_MODULE
EOF
}

action=${1:-}
case "$action" in
    --dry-run|--submit) shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
stage2_only=false
if [[ ${1:-} == --stage2-only ]]; then
    stage2_only=true
    shift
fi
if (( $# > 1 )); then usage >&2; exit 2; fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
config=$(realpath -- "${1:-$repo/scripts/full_dataset/config.json}")
cd "$repo"

# Resolve relative paths and defaults before Slurm queues either stage.
python_bin=${PIPELINE_CONFIG_PYTHON:-python3}
resolved=$("$python_bin" -c 'import json,sys
from pathlib import Path
from scripts.full_dataset.common import load_config
print(json.dumps(load_config(Path(sys.argv[1])), indent=2))' "$config")
settings=$("$python_bin" -c 'import json,sys
c=json.load(sys.stdin)
print(len(c["geometries"]), c["workers"] * c["threads_per_worker"], c["combined_threads"])
print(c["output_dir"])' <<< "$resolved")
read -r n_geometry geometry_cpus combined_cpus <<< "${settings%%$'\n'*}"
outdir=${settings#*$'\n'}
logdir=$(realpath -m -- "${PIPELINE_LOG_DIR:-$outdir/slurm_logs}")
concurrency=${GEOMETRY_CONCURRENCY:-2}
if [[ ! $concurrency =~ ^[1-9][0-9]*$ ]]; then
    echo "GEOMETRY_CONCURRENCY must be a positive integer" >&2
    exit 2
fi
common=(--parsable --chdir="$repo" --partition="${PIPELINE_PARTITION:-agsmall}")
if [[ -n ${PIPELINE_ACCOUNT:-} ]]; then common+=(--account="$PIPELINE_ACCOUNT"); fi

if [[ $action == --submit ]]; then
    mkdir -p -- "$logdir"
    config=$(mktemp "$logdir/config.XXXXXXXX.json")
    printf '%s\n' "$resolved" > "$config"
fi
geometry=(sbatch "${common[@]}" --cpus-per-task="$geometry_cpus"
    --mem="${GEOMETRY_MEM:-16G}" --time="${GEOMETRY_TIME:-04:00:00}"
    --array="0-$((n_geometry - 1))%$concurrency" --output="$logdir/geometry-%A_%a.log"
    "$repo/slurm/process_geometries.sbatch" "$config")
combined=(sbatch "${common[@]}" --cpus-per-task="$combined_cpus"
    --mem="${COMBINED_MEM:-160G}" --time="${COMBINED_TIME:-12:00:00}"
    --output="$logdir/combined-%j.log")

if [[ $stage2_only == false ]]; then
    if [[ $action == --dry-run ]]; then
        printf '%q ' "${geometry[@]}"; printf '\n'
        array_job=ARRAY_JOB_ID
    else
        submitted=$("${geometry[@]}")
        array_job=${submitted%%;*}
        [[ $array_job =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch job ID: $submitted" >&2; exit 1; }
        printf 'Geometry array %s using %s\n' "$array_job" "$config"
    fi
    combined+=(--dependency="afterok:$array_job" --kill-on-invalid-dep=yes)
fi
combined+=("$repo/slurm/combined_analysis.sbatch" "$config")
if [[ $action == --dry-run ]]; then
    printf '%q ' "${combined[@]}"; printf '\n'
else
    submitted=$("${combined[@]}")
    printf 'Combined analysis %s using %s\n' "$submitted" "$config"
fi
