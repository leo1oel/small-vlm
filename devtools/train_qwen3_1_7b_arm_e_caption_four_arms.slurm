#!/usr/bin/env bash
#SBATCH --job-name=cap17b-arme
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=23:45:00
#SBATCH --requeue
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-1.7b-arm-e-four-arm-20260904/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-1.7b-arm-e-four-arm-20260904/logs/%x-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-1.7b-arm-e-four-arm-20260904
SOURCE=/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b/checkpoint-12520
ARM=${1:-}
MODE=${2:-}

case "$ARM" in
  external)
    CONFIG=exp-qwen3-1.7b-arm-e-encoder-recap-caption
    ;;
  native-ce)
    CONFIG=exp-native-qwen3-1.7b-siglip2-naflex-arm-e-attn-copy-ce-only-caption-full
    ;;
  native-retention)
    CONFIG=exp-native-qwen3-1.7b-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
    ;;
  conditional)
    CONFIG=exp-native-qwen3-1.7b-siglip2-naflex-arm-e-conditional-image-reader-caption-full
    ;;
  *)
    echo "usage: sbatch $0 {external|native-ce|native-retention|conditional} {smoke|resume-smoke|full}" >&2
    exit 2
    ;;
esac

case "$MODE" in
  smoke)
    # Keep the invalid one-token-tokenizer smoke artifacts immutable for the
    # failure record; corrected smokes use a fresh output/resume chain.
    OUTPUT="$ROOT/$ARM/smoke-corrected"
    RESUME=null
    MAX_STEPS=3
    SAVE_STEPS=1
    MILESTONES='[1,3]'
    REPORT_TO=none
    ;;
  resume-smoke)
    OUTPUT="$ROOT/$ARM/resume-smoke-corrected"
    RESUME="$ROOT/$ARM/smoke-corrected/checkpoint-1"
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    REPORT_TO=none
    ;;
  full)
    OUTPUT="$ROOT/$ARM/full"
    RESUME=null
    MAX_STEPS=22667
    SAVE_STEPS=1000
    MILESTONES='[100,500,1000,5000,10000,15000,20000,22667]'
    REPORT_TO=wandb
    ;;
  *)
    echo "usage: sbatch $0 {external|native-ce|native-retention|conditional} {smoke|resume-smoke|full}" >&2
    exit 2
    ;;
esac

if [[ ! -f "$SOURCE/model.safetensors" || ! -f "$SOURCE/vision_distill_config.json" ]]; then
  echo "incomplete Stage-1 source: $SOURCE" >&2
  exit 1
fi
if [[ "$MODE" == resume-smoke && ! -f "$RESUME/trainer_state.json" ]]; then
  echo "resume checkpoint is missing: $RESUME" >&2
  exit 1
fi

mkdir -p "$ROOT/logs" "$ROOT/wandb" "$OUTPUT"
cd "$REPO"
if [[ ! -x "${LMOD_CMD:-}" && -x /opt/ohpc/admin/lmod/lmod/libexec/lmod ]]; then
  export LMOD_CMD=/opt/ohpc/admin/lmod/lmod/libexec/lmod
  export LMOD_SETTARG_CMD=:
fi
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
: "${CUDA_HOME:?cuda/13.0.0 module did not set CUDA_HOME}"
source .venv/bin/activate
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
export VISION_DISTILL_CHECKPOINT="$SOURCE"
export ARME_ENCODER_CHECKPOINT="$SOURCE"
export VLM_DISABLE_CUDNN_SDPA=1
export VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_PROJECT="${WANDB_PROJECT:-small-vlm}"
export WANDB_RUN_GROUP=qwen3-1.7b-arm-e-four-arm-20260904
export WANDB_JOB_TYPE=caption-sft
export WANDB_NAME="qwen3-1.7b/$ARM/$MODE"
export WANDB_DIR="$ROOT/wandb"
export WANDB_RUN_ID="qwen3-1.7b-arm-e-$ARM-$MODE-20260904"
export WANDB_RESUME=allow
mkdir -p "$MSC_CACHE_DIR" "$WANDB_DIR"

echo "job=${SLURM_JOB_ID:-local} host=$(hostname) arm=$ARM mode=$MODE"
echo "config=$CONFIG source=$SOURCE output=$OUTPUT resume=$RESUME"
echo "contract=Qwen3-1.7B, 4xH200, token_budget=4000/rank, grad_accum=4, max_steps=$MAX_STEPS"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="qwen3-1.7b-arm-e-$ARM-$MODE-20260904" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  trainer.resume_from_checkpoint="$RESUME" \
  trainer.report_to="$REPORT_TO" \
  hydra.run.dir="$OUTPUT/hydra"

echo "completed arm=$ARM mode=$MODE end=$(date -Is)"
