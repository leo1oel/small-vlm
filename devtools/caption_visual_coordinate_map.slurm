#!/usr/bin/env bash
#SBATCH --job-name=caption-coord-map
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
ENCODER_CHECKPOINT=${ENCODER_CHECKPOINT:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}
INTEGRATED_CHECKPOINT=${INTEGRATED_CHECKPOINT:-$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667}
FIT_SET=${FIT_SET:-$ROOT/caption-interface-analysis/training-subspace-set-64}
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/visual-coordinate-map-final}
FIT_SAMPLES=${FIT_SAMPLES:-64}
EVAL_SAMPLES=${EVAL_SAMPLES:-12}
TOKENS_PER_IMAGE=${TOKENS_PER_IMAGE:-64}
MAX_TARGET_TOKENS=${MAX_TARGET_TOKENS:-64}
RIDGE=${RIDGE:-0.001}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env
set +a

export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
mkdir -p "$OUTPUT" /gpfs/scrubbed/jiawei/vision-transplant-caption/eval

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u devtools/caption_visual_coordinate_map.py \
  --encoder-checkpoint "$ENCODER_CHECKPOINT" \
  --integrated-checkpoint "$INTEGRATED_CHECKPOINT" \
  --fit-set-dir "$FIT_SET" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT" \
  --fit-samples "$FIT_SAMPLES" \
  --eval-samples "$EVAL_SAMPLES" \
  --tokens-per-image "$TOKENS_PER_IMAGE" \
  --max-target-tokens "$MAX_TARGET_TOKENS" \
  --ridge "$RIDGE"

echo "end=$(date --iso-8601=seconds)"
