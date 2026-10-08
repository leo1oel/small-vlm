#!/usr/bin/env bash
#SBATCH --job-name=fsal-caption-eval
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --array=0-2%1
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/caption-eval-%A-%a.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/caption-eval-%A-%a.log

set -euo pipefail
REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825
RUN=${FULLY_SHARED_EVAL_RUN:-$ROOT/caption-pilot}
STEPS=(100 500 1000)
STEP=${STEPS[$SLURM_ARRAY_TASK_ID]}
CHECKPOINT="$RUN/checkpoint-$STEP"
OUTPUT="$ROOT/eval/caption-step-$STEP/recap-grounding-12"
EVAL_SET=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
export WANDB_MODE=disabled
mkdir -p "$OUTPUT" "$MSC_CACHE_DIR"

python -u devtools/eval_recap_caption.py "$CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT" \
  --max-new-tokens 96 \
  --wandb-project small-vlm \
  --wandb-group fully-shared-all-layer-primary-20260825 \
  --wandb-name "fully-shared-all-layer/caption-eval-step-$STEP" \
  --wandb-run-id "fsal-caption-eval-$STEP-20260825"
