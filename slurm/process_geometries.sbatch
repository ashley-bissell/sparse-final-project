#!/usr/bin/env bash
#SBATCH --job-name=pore-geometries
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

config=${1:?Pass an absolute pipeline configuration path}
module load "${PIPELINE_PYTHON_MODULE:-python3/3.12.4_anaconda2024.06-1_libmamba}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
geometries=$(python -m scripts.full_dataset.run_geometry --config "$config" --list-geometries)
read -r -a geometry <<< "$geometries"
index=${SLURM_ARRAY_TASK_ID:?Run this script as a Slurm array}
[[ $index =~ ^[0-9]+$ && $index -lt ${#geometry[@]} ]]
exec python -m scripts.full_dataset.run_geometry --config "$config" --dyn "${geometry[$index]}"
