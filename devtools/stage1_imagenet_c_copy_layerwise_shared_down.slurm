#!/usr/bin/env bash
#SBATCH --job-name=vlm-shared-down
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/shared-down-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/shared-down-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CONFIG=${SHARED_DOWN_CONFIG:-exp-native-qwen3-siglip2-naflex-arm-c-copy-layerwise-shared-down-imagenet-s1}
RUN=${SHARED_DOWN_RUN:-$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-layerwise-shared-down}
NUM_GPUS=${SHARED_DOWN_NUM_GPUS:-4}
SMOKE=${SHARED_DOWN_SMOKE:-0}
SMOKE_BATCH=${SHARED_DOWN_SMOKE_BATCH:-16}
MAX_STEPS=${SHARED_DOWN_MAX_STEPS:-}
RUN_ID=${SHARED_DOWN_WANDB_RUN_ID:-s2nim10ccopylayerwiseshareddown20260824}
EXTRA_OVERRIDES=("$@")

cd "$REPO"
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0

export DS_SKIP_CUDA_CHECK=1
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=${SHARED_DOWN_WANDB_GROUP:-vd-imagenet-siglip2-naflex-shared-down}
export WANDB_JOB_TYPE=${SHARED_DOWN_WANDB_JOB_TYPE:-arm-c-copy-layerwise-shared-down}
export WANDB_NAME=${SHARED_DOWN_WANDB_NAME:-arm-c-copy-layerwise-shared-down/distillation}
export WANDB_TAGS=${SHARED_DOWN_WANDB_TAGS:-imagenet,arm-c-copy,layerwise-distillation,shared-down,shared-norm,shared-attention,vision-distill,siglip2-naflex,28-layer}
export WANDB_RUN_ID="$RUN_ID"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

overrides=(
  trainer.output_dir="$RUN"
  hydra.run.dir="$RUN/hydra"
)
if [[ -n "$MAX_STEPS" ]]; then
  overrides+=(
    trainer.max_steps="$MAX_STEPS"
    trainer.save_steps="$MAX_STEPS"
    trainer.milestone_save_steps="[$MAX_STEPS]"
  )
fi
if [[ "$SMOKE" == 1 ]]; then
  export WANDB_MODE=disabled
  overrides+=(
    trainer.max_steps=3
    trainer.per_device_train_batch_size="$SMOKE_BATCH"
    trainer.gradient_accumulation_steps=1
    trainer.save_strategy=no
    trainer.milestone_save_steps=[]
    trainer.report_to=none
    model.visual_distill.visualization_steps=0
  )
fi

echo "[shared-down-stage1] start=$(date -Is) node=$(hostname) smoke=$SMOKE smoke_batch=$SMOKE_BATCH max_steps=${MAX_STEPS:-config} gpus=$NUM_GPUS run=$RUN"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  -m vlm -cn "$CONFIG" \
  "${overrides[@]}" \
  "${EXTRA_OVERRIDES[@]}"
echo "[shared-down-stage1] end=$(date -Is)"
