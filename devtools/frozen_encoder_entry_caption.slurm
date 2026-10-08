#!/usr/bin/env bash
#SBATCH --job-name=frozen-vision-entry
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=23:45:00
#SBATCH --requeue
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-entry-2x2/slurm-%x-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-entry-2x2/slurm-%x-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
SOURCE="${VISION_SOURCE:?set VISION_SOURCE=siglip2 or armc}"
ENTRY_LAYER="${VISION_ENTRY_LAYER:?set VISION_ENTRY_LAYER=1 or 16}"
MAX_STEPS="${VISION_ENTRY_MAX_STEPS:-1000}"
TOKEN_BUDGET="${VISION_ENTRY_TOKEN_BUDGET:-12000}"
GPUS_PER_NODE="${VISION_ENTRY_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-2}}"
ROOT="${VISION_ENTRY_ROOT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-entry-2x2}"
TRAIN_VISION_MODEL="${VISION_ENTRY_TRAIN_VISION_MODEL:-false}"
ARMC_NUM_LAYERS="${VISION_ENTRY_ARMC_NUM_LAYERS:-null}"

if [[ "$ENTRY_LAYER" != 1 && "$ENTRY_LAYER" != 16 ]]; then
  echo "VISION_ENTRY_LAYER must be 1 or 16 for the matched 2x2, got $ENTRY_LAYER" >&2
  exit 2
fi
if ((GPUS_PER_NODE < 1 || 4 % GPUS_PER_NODE != 0)); then
  echo "GPUS_PER_NODE must be a positive divisor of the 4-GPU reference world size, got $GPUS_PER_NODE" >&2
  exit 2
fi
if [[ "$TRAIN_VISION_MODEL" != true && "$TRAIN_VISION_MODEL" != false ]]; then
  echo "VISION_ENTRY_TRAIN_VISION_MODEL must be true or false, got $TRAIN_VISION_MODEL" >&2
  exit 2
fi
if [[ "$SOURCE" != armc && "$ARMC_NUM_LAYERS" != null ]]; then
  echo "VISION_ENTRY_ARMC_NUM_LAYERS is only valid for VISION_SOURCE=armc" >&2
  exit 2
fi
GRAD_ACCUM="${VISION_ENTRY_GRAD_ACCUM:-$((4 / GPUS_PER_NODE))}"

case "$SOURCE" in
  siglip2)
    CONFIG=exp-qwen3-siglip2-naflex-recap-caption
    ;;
  armc)
    CONFIG=exp-qwen3-arm-c-encoder-recap-caption
    ;;
  *)
    echo "VISION_SOURCE must be siglip2 or armc, got $SOURCE" >&2
    exit 2
    ;;
esac

TRAINING_MODE=frozen
if [[ "$TRAIN_VISION_MODEL" == true ]]; then
  TRAINING_MODE=trainable
fi
DEPTH_TAG=""
if [[ "$ARMC_NUM_LAYERS" != null ]]; then
  DEPTH_TAG="-tower${ARMC_NUM_LAYERS}"
fi
RUN_KEY="${SOURCE}${DEPTH_TAG}-l${ENTRY_LAYER}-${TRAINING_MODE}-${MAX_STEPS}step"
RUN_DIR="${VISION_ENTRY_RUN_DIR:-$ROOT/$RUN_KEY}"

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
mkdir -p "$RUN_DIR" "$MSC_CACHE_DIR"

export WANDB_ENTITY="${WANDB_ENTITY:-leonardo666-tsinghua-university}"
export WANDB_PROJECT="${WANDB_PROJECT:-small-vlm}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-encoder-entry-controls}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-caption-sft-pilot}"
export WANDB_NAME="${WANDB_NAME:-mechanism/$RUN_KEY}"
export WANDB_TAGS="${WANDB_TAGS:-mechanism,${TRAINING_MODE}-vision,${SOURCE},entry-l${ENTRY_LAYER},caption-sft}"
export WANDB_DIR="${WANDB_DIR:-$RUN_DIR/wandb}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-qwen3-0.6b-$RUN_KEY}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"
mkdir -p "$WANDB_DIR"

echo "node=$(hostname) job=${SLURM_JOB_ID} source=$SOURCE tower_layers=$ARMC_NUM_LAYERS entry=L$ENTRY_LAYER vision=$TRAINING_MODE steps=$MAX_STEPS gpus=$GPUS_PER_NODE grad_accum=$GRAD_ACCUM start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$GPUS_PER_NODE" \
  -m vlm -cn "$CONFIG" \
  dataset.batch_token_budget="$TOKEN_BUDGET" \
  dataset.num_workers=8 \
  trainer.attn_implementation=sdpa_xmodal \
  trainer.unfreeze.train_vision_model="$TRAIN_VISION_MODEL" \
  trainer.unfreeze.train_language_model=true \
  trainer.unfreeze.train_connector=true \
  trainer.gradient_accumulation_steps="$GRAD_ACCUM" \
  trainer.resume_from_checkpoint=null \
  trainer.from_pretrained=null \
  trainer.max_steps="$MAX_STEPS" \
  trainer.milestone_save_steps="[100,250,500,1000]" \
  trainer.run_name="mechanism/$RUN_KEY" \
  trainer.output_dir="$RUN_DIR" \
  model.cross_modal_mask.mode=delayed_vision \
  model.cross_modal_mask.window="[1,28]" \
  model.cross_modal_mask.text_fusion_start_layer="$ENTRY_LAYER" \
  model.visual_encoder.armc_num_layers="$ARMC_NUM_LAYERS" \
  hydra.run.dir="$RUN_DIR/hydra"

echo "end=$(date --iso-8601=seconds)"
