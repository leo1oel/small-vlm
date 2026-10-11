#!/usr/bin/env bash
#SBATCH --job-name=e4-data-stage1
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/e4-data-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/e4-data-%j.log

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CASE=${CASE:?set CASE=cc12m, dcvlm-subset, or equal-mixture}
CONFIG="exp-e4-data-$CASE"
RUN="$ROOT/e4-data-$CASE-arm-e-final-only-12520"

cd "$REPO"
source .venv/bin/activate
vlm_load_modules
export DS_SKIP_CUDA_CHECK=1 PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
vlm_wandb_env "$ROOT/wandb" "e4-data-$CASE"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

args=(-m vlm -cn "$CONFIG" trainer.run_name="$WANDB_NAME")
if [[ "${SMOKE:-0}" == 1 ]]; then
  smoke="$ROOT/e4-data-smoke-$CASE-$SLURM_JOB_ID"
  args+=(trainer.max_steps=1 trainer.save_steps=1 trainer.milestone_save_steps='[1]'
         trainer.output_dir="$smoke" hydra.run.dir="$smoke/hydra")
fi
echo "[e4-data] case=$CASE smoke=${SMOKE:-0} start=$(date -Is)"
python -u -m torch.distributed.run --standalone --nproc_per_node 4 "${args[@]}"
