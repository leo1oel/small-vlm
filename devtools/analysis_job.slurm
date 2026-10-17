#!/usr/bin/env bash
#SBATCH --job-name=analysis
#SBATCH --time=02:00:00
# One analysis script of devtools/ in the cluster's library env, with provenance:
#   devtools/submit.sh eval [sbatch options] devtools/analysis_job.slurm <output dir> <script.py> [args...]
#   devtools/submit.sh api --cpus-per-task=4 --mem=32G devtools/analysis_job.slurm <output dir> <script.py> [args...]
# The job shape alone decides the hardware: `eval` brings one GPU (a MIG slice on
# Tillicum), `api` none, since this file requests no GPU itself. <output dir> receives
# write_provenance's commit, cluster and environment records.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
OUTPUT_DIR=${1:?output dir}
SCRIPT=${2:?script in devtools/}
shift 2
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} VLM_DISABLE_CUDNN_SDPA=1
mkdir -p "$OUTPUT_DIR"
source devtools/launcher_provenance.sh
write_provenance "$OUTPUT_DIR"
echo "[analysis] $SCRIPT $* start $(date --iso-8601=seconds) on $(hostname)"
python -u "devtools/$SCRIPT" "$@"
echo "[analysis] $SCRIPT done $(date --iso-8601=seconds)"
