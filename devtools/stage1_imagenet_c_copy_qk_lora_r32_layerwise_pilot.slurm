#!/usr/bin/env bash
#SBATCH --job-name=vlm-ccopy-qklora
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/c-copy-qk-lora-r32-layerwise-pilot-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/c-copy-qk-lora-r32-layerwise-pilot-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN="$ROOT/campaign-siglip2-naflex-imagenet-arm-c-copy-qk-lora-r32-layerwise-1ep-pilot"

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
export WANDB_RUN_GROUP=vd-imagenet-siglip2-naflex-mechanism-pilots
export WANDB_JOB_TYPE=arm-c-copy-qk-lora-layerwise-pilot
export WANDB_NAME=arm-c-copy-qk-lora-r32-layerwise-1ep-pilot/distillation
export WANDB_TAGS=imagenet,arm-c-copy,qk-lora,rank-32,rslora,layerwise-distillation,vision-distill,siglip2-naflex,28-layer,1ep-pilot
export WANDB_RUN_ID=s2nimccopyqklorar32layerwise1eppilot20260816
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

echo "[stage1-c-copy-qk-lora-pilot] start=$(date -Is) node=$(hostname) target_step=1252"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn exp-native-qwen3-siglip2-naflex-arm-c-copy-qk-lora-r32-layerwise-imagenet-pilot
echo "[stage1-c-copy-qk-lora-pilot] end=$(date -Is)"
