#!/usr/bin/env bash
#SBATCH --job-name=caption-prefix-traj
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ENCODER_CHECKPOINT="${ENCODER_CHECKPOINT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}"
INTEGRATED_CHECKPOINT="${INTEGRATED_CHECKPOINT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-siglip2-naflex-arm-c-copy-alllayer-message-coslog-continued-distill-1k/checkpoint-1000}"
EVAL_SET="${CAPTION_EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}"
OUTPUT="${CAPTION_PREFIX_TRAJECTORY_OUTPUT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-interface-analysis/prefix-trajectory-message-1k}"
MAX_SAMPLES="${CAPTION_PREFIX_TRAJECTORY_MAX_SAMPLES:-12}"
MAX_PREFIX_TOKENS="${CAPTION_PREFIX_TRAJECTORY_MAX_TOKENS:-32}"

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env
set +a

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
mkdir -p "$OUTPUT" /gpfs/scrubbed/jiawei/vision-transplant-caption/eval

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "encoder=$ENCODER_CHECKPOINT"
echo "integrated=$INTEGRATED_CHECKPOINT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u devtools/caption_prefix_trajectory.py \
  --encoder-checkpoint "$ENCODER_CHECKPOINT" \
  --integrated-checkpoint "$INTEGRATED_CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT" \
  --max-samples "$MAX_SAMPLES" \
  --max-prefix-tokens "$MAX_PREFIX_TOKENS"

echo "end=$(date --iso-8601=seconds)"
