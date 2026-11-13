#!/usr/bin/env bash
# usage: sbatch [opts] job.sh <repo checkout> <command...>   (runs <command> from the checkout)
set -euo pipefail
R=$1; shift
export REPO=$R
source "$R/devtools/cluster_env.sh"
export PYTHONPATH=$R/src:$R/devtools OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export VLM_DISABLE_CUDNN_SDPA=1
command -v nvidia-smi >/dev/null && nvidia-smi -L || true
echo "host=$(hostname -s) job=${SLURM_JOB_ID:-} start=$(date -u +%FT%TZ) head=$(git -C "$R" rev-parse HEAD 2>/dev/null || cat "$R/COMMIT")"
( cd "$R" && "$@" )
echo "end=$(date -u +%FT%TZ)"
