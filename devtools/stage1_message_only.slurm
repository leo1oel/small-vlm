#!/usr/bin/env bash
#SBATCH --job-name=armc-message-only-s1
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/message-only-s1-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/message-only-s1-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-message-only-imagenet-s1
RUN=${MESSAGE_ONLY_STAGE1_RUN:-$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-message-only}
NUM_GPUS=${MESSAGE_ONLY_NUM_GPUS:-4}
SMOKE=${MESSAGE_ONLY_SMOKE:-0}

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
export WANDB_RUN_GROUP=vd-imagenet-siglip2-naflex-message-only
export WANDB_JOB_TYPE=arm-c-copy-message-only
export WANDB_NAME=arm-c-copy-message-only/distillation
export WANDB_TAGS=imagenet,arm-c-copy,message-only,write-before-read,vision-distill,siglip2-naflex,28-layer
export WANDB_RUN_ID=armccopymessageonly20260819
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

overrides=(
  trainer.output_dir="$RUN"
  hydra.run.dir="$RUN/hydra"
)
if [[ "$SMOKE" == 1 ]]; then
  export WANDB_MODE=disabled
  overrides+=(
    trainer.max_steps=3
    trainer.per_device_train_batch_size=8
    trainer.gradient_accumulation_steps=1
    trainer.save_strategy=no
    trainer.milestone_save_steps=[]
    trainer.report_to=none
    model.visual_distill.visualization_steps=0
  )
fi

echo "[message-only-stage1] start=$(date -Is) node=$(hostname) smoke=$SMOKE gpus=$NUM_GPUS run=$RUN"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  -m vlm -cn "$CONFIG" \
  "${overrides[@]}"
echo "[message-only-stage1] end=$(date -Is)"
