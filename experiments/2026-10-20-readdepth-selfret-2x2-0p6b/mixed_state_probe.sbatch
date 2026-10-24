#!/bin/bash
#SBATCH --account=video --partition=gpu-h200-mig --gpus=1 --cpus-per-task=2 --mem=30G
#SBATCH --job-name=sma56-mixed-probe --output=/gpfs/scrubbed/jiawei/svlm-sma56-run/logs/%x-%j.out
# Usage: REPO=<checkout> sbatch --time=.. experiments/2026-10-20-readdepth-selfret-2x2-0p6b/mixed_state_probe.sbatch <out dir> <ckpt> [<ckpt> ...]
# Writes <out dir>/<checkpoint basename>/mixed_state_probe.json per checkpoint. LIMIT=N for a smoke.
set -euo pipefail
cd "$REPO"
source "$REPO/devtools/cluster_env.sh"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false TMPDIR=/gpfs/scrubbed/jiawei/svlm-sma56-run/tmp
out=$1; shift
for ckpt in "$@"; do
  python -u experiments/2026-10-20-readdepth-selfret-2x2-0p6b/mixed_state_probe.py \
    --checkpoint "$ckpt" --output "$out/$(basename "$ckpt")/mixed_state_probe.json" --limit "${LIMIT:-0}"
done
