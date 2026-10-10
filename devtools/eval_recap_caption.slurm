#!/usr/bin/env bash
#SBATCH --job-name=caption-eval-azure
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
RUN_ROOT="${CAPTION_EVAL_RUN_ROOT:-/gpfs/scrubbed/jiawei/vision-transplant-caption}"
STEP="${CAPTION_EVAL_STEP:-1000}"
CHECKPOINT="${CAPTION_EVAL_CHECKPOINT:-$RUN_ROOT/encoder-recap-clean-v1/checkpoint-$STEP}"
EVAL_SET="${CAPTION_EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}"
OUTPUT="${CAPTION_EVAL_OUTPUT:-$RUN_ROOT/eval/checkpoint-$STEP}"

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
export MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
export WANDB_DIR="$RUN_ROOT/wandb"
export WANDB_MODE="${WANDB_MODE:-online}"
mkdir -p "$OUTPUT" "$EVAL_SET" "$MSC_CACHE_DIR" "$WANDB_DIR"

echo "node=$(hostname) job=${SLURM_JOB_ID} checkpoint=$CHECKPOINT start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

EXTRA_ARGS=()
if [[ "${CAPTION_EVAL_DISABLE_CROSS_MODAL_LOGIT:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--disable-cross-modal-logit)
fi
if [[ -n "${CAPTION_EVAL_VISUAL_TEXT_FFN_MIX:-}" ]]; then
  EXTRA_ARGS+=(--visual-text-ffn-mix "$CAPTION_EVAL_VISUAL_TEXT_FFN_MIX")
fi
if [[ "${CAPTION_EVAL_PLAIN_READ_TOKEN:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--plain-caption-read-token)
fi
if [[ -n "${CAPTION_EVAL_TEXT_FUSION_START_LAYER:-}" ]]; then
  EXTRA_ARGS+=(--text-fusion-start-layer "$CAPTION_EVAL_TEXT_FUSION_START_LAYER")
fi
if [[ -n "${CAPTION_EVAL_IMAGE_LOGIT_BIAS:-}" ]]; then
  EXTRA_ARGS+=(--image-logit-bias "$CAPTION_EVAL_IMAGE_LOGIT_BIAS")
fi
if [[ "${CAPTION_EVAL_BALANCED_MOT:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--balanced-mot-softmax)
fi
if [[ "${CAPTION_EVAL_EQUAL_GROUP_MOT:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--equal-group-mot-softmax)
fi
if [[ -n "${CAPTION_EVAL_EDGE_READ_TRANSFORM:-}" ]]; then
  EXTRA_ARGS+=(--edge-read-transform "$CAPTION_EVAL_EDGE_READ_TRANSFORM")
fi
if [[ -n "${CAPTION_EVAL_READER_ORACLE_SOURCE:-}" ]]; then
  if [[ -z "${CAPTION_EVAL_READER_ORACLE_COMPONENTS:-}" ]]; then
    echo "CAPTION_EVAL_READER_ORACLE_COMPONENTS is required with CAPTION_EVAL_READER_ORACLE_SOURCE" >&2
    exit 2
  fi
  EXTRA_ARGS+=(
    --reader-oracle-source "$CAPTION_EVAL_READER_ORACLE_SOURCE"
    --reader-oracle-components "$CAPTION_EVAL_READER_ORACLE_COMPONENTS"
  )
fi
if [[ -n "${CAPTION_EVAL_RESET_STAGE1_WRITER_SOURCE:-}" ]]; then
  if [[ -z "${CAPTION_EVAL_RESET_STAGE1_WRITER_COMPONENTS:-}" ]]; then
    echo "CAPTION_EVAL_RESET_STAGE1_WRITER_COMPONENTS is required with CAPTION_EVAL_RESET_STAGE1_WRITER_SOURCE" >&2
    exit 2
  fi
  EXTRA_ARGS+=(
    --reset-stage1-writer-source "$CAPTION_EVAL_RESET_STAGE1_WRITER_SOURCE"
    --reset-stage1-writer-components "$CAPTION_EVAL_RESET_STAGE1_WRITER_COMPONENTS"
  )
fi
if [[ -n "${CAPTION_EVAL_ROLE_WRITER_ORACLE_SOURCE:-}" ]]; then
  if [[ -z "${CAPTION_EVAL_ROLE_WRITER_ORACLE_COMPONENTS:-}" ]]; then
    echo "CAPTION_EVAL_ROLE_WRITER_ORACLE_COMPONENTS is required with CAPTION_EVAL_ROLE_WRITER_ORACLE_SOURCE" >&2
    exit 2
  fi
  EXTRA_ARGS+=(
    --role-writer-oracle-source "$CAPTION_EVAL_ROLE_WRITER_ORACLE_SOURCE"
    --role-writer-oracle-components "$CAPTION_EVAL_ROLE_WRITER_ORACLE_COMPONENTS"
  )
fi
if [[ -n "${CAPTION_EVAL_OFFSETS:-}" ]]; then
  read -r -a eval_offsets <<< "$CAPTION_EVAL_OFFSETS"
  EXTRA_ARGS+=(--offsets "${eval_offsets[@]}")
fi
if [[ -n "${CAPTION_EVAL_MAX_NEW_TOKENS:-}" ]]; then
  EXTRA_ARGS+=(--max-new-tokens "$CAPTION_EVAL_MAX_NEW_TOKENS")
fi

python -u devtools/eval_recap_caption.py "$CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT" \
  --wandb-entity leonardo666-tsinghua-university \
  --wandb-project small-vlm \
  --wandb-group "${WANDB_RUN_GROUP:-vd-transplant-caption-functionality}" \
  --wandb-name "${WANDB_NAME:-pretrained/caption-eval-ckpt${STEP}}" \
  --wandb-run-id "${WANDB_RUN_ID:-vd-transplant-caption-eval-ckpt${STEP}}" \
  "${EXTRA_ARGS[@]}"

echo "end=$(date --iso-8601=seconds)"
