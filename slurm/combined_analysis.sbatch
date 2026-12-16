#!/usr/bin/env bash
#SBATCH --job-name=pore-combined
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

config=${1:?Pass an absolute pipeline configuration path}
module load "${PIPELINE_PYTHON_MODULE:-python3/3.12.4_anaconda2024.06-1_libmamba}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec python -m scripts.full_dataset.run_combined --config "$config"
