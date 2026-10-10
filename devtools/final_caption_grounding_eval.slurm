#!/usr/bin/env bash
#SBATCH --job-name=caption-ground
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/final-grounding-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/final-grounding-%j.log

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
CHECKPOINT=${FINAL_CAPTION_CHECKPOINT:?set FINAL_CAPTION_CHECKPOINT}
OUTPUT=${FINAL_CAPTION_OUTPUT:?set FINAL_CAPTION_OUTPUT}
NAME=${FINAL_CAPTION_NAME:?set FINAL_CAPTION_NAME}
EVAL_SET=${FINAL_CAPTION_EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
SHARD=${FINAL_CAPTION_SHARD:-}
OFFSETS=${FINAL_CAPTION_OFFSETS:-}
PRESERVE_IMAGE_MASS=${FINAL_CAPTION_PRESERVE_IMAGE_MASS:-0}
PRESERVE_IMAGE_O_SCALE=${FINAL_CAPTION_PRESERVE_IMAGE_O_SCALE:-1.0}
ROLE_WRITER_SOURCE=${FINAL_CAPTION_ROLE_WRITER_SOURCE:-}
ROLE_WRITER_COMPONENTS=${FINAL_CAPTION_ROLE_WRITER_COMPONENTS:-}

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

EXTRA_ARGS=()
if [[ -n "$SHARD" ]]; then
  EXTRA_ARGS+=(--shard "$SHARD")
fi
if [[ -n "$OFFSETS" ]]; then
  read -r -a eval_offsets <<<"$OFFSETS"
  EXTRA_ARGS+=(--offsets "${eval_offsets[@]}")
fi
if [[ "$PRESERVE_IMAGE_MASS" == 1 ]]; then
  EXTRA_ARGS+=(
    --preserve-conditional-image-mass
    --conditional-image-o-scale "$PRESERVE_IMAGE_O_SCALE"
  )
elif [[ "$PRESERVE_IMAGE_MASS" != 0 ]]; then
  echo "FINAL_CAPTION_PRESERVE_IMAGE_MASS must be 0 or 1" >&2
  exit 2
fi
if [[ -n "$ROLE_WRITER_SOURCE" || -n "$ROLE_WRITER_COMPONENTS" ]]; then
  if [[ -z "$ROLE_WRITER_SOURCE" || -z "$ROLE_WRITER_COMPONENTS" ]]; then
    echo "FINAL_CAPTION_ROLE_WRITER_SOURCE and COMPONENTS must be set together" >&2
    exit 2
  fi
  EXTRA_ARGS+=(
    --role-writer-oracle-source "$ROLE_WRITER_SOURCE"
    --role-writer-oracle-components "$ROLE_WRITER_COMPONENTS"
  )
fi

python -u devtools/eval_recap_caption.py "$CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT" \
  --max-new-tokens 1024 \
  --wandb-project small-vlm \
  --wandb-group fully-shared-k16-full-20260825 \
  --wandb-name "$NAME" \
  --wandb-run-id "$NAME" \
  "${EXTRA_ARGS[@]}"
