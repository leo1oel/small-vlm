#!/usr/bin/env bash
#SBATCH --job-name=attention-routing-eval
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
: "${CKPT:?Set CKPT to the integrated VLM checkpoint}"
: "${TEACHER:?Set TEACHER to the encoder-backed caption teacher checkpoint}"
: "${OUT:?Set OUT to the destination results.json}"

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
EVAL_SET_DIR="${EVAL_SET_DIR:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}"
MAX_QUERIES="${MAX_QUERIES:-16}"
MESSAGE_WEIGHT="${MESSAGE_WEIGHT:-0}"
MESSAGE_CONTENT_WEIGHT="${MESSAGE_CONTENT_WEIGHT:-0}"
MESSAGE_CONTENT_CENTERED="${MESSAGE_CONTENT_CENTERED:-false}"
MESSAGE_CONTENT_VECTOR_WEIGHT="${MESSAGE_CONTENT_VECTOR_WEIGHT:-0}"
MESSAGE_CONTENT_TARGET_SCALE="${MESSAGE_CONTENT_TARGET_SCALE:-1}"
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

content_centered_args=()
if [[ "$MESSAGE_CONTENT_CENTERED" == true ]]; then
  content_centered_args+=(--message-content-centered)
fi

python -u devtools/eval_attention_routing.py "$CKPT" \
  --teacher-checkpoint "$TEACHER" \
  --eval-set-dir "$EVAL_SET_DIR" \
  --output "$OUT" \
  --max-queries "$MAX_QUERIES" \
  --message-weight "$MESSAGE_WEIGHT" \
  --message-content-weight "$MESSAGE_CONTENT_WEIGHT" \
  --message-content-vector-weight "$MESSAGE_CONTENT_VECTOR_WEIGHT" \
  --message-content-target-scale "$MESSAGE_CONTENT_TARGET_SCALE" \
  "${content_centered_args[@]}"
