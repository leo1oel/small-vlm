#!/usr/bin/env bash
#SBATCH --job-name=vlm-ccopy-lwstdmse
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
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/c-copy-layerwise-online-standardized-mse-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/c-copy-layerwise-online-standardized-mse-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-layerwise-online-standardized-mse"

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
export WANDB_RUN_GROUP=vd-imagenet-siglip2-naflex-10ep
export WANDB_JOB_TYPE=arm-c-copy-layerwise-online-standardized-mse
export WANDB_NAME=arm-c-copy-layerwise-online-standardized-mse-w02/distillation
export WANDB_TAGS=imagenet,arm-c-copy,layerwise-distillation,online-standardization,mse,vision-distill,siglip2-naflex,28-layer,10ep,text-copy-init,per-layer-stats
export WANDB_RUN_ID=s2nim10ccopylayerwiseonlinestdmse20260814
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

echo "[stage1-c-copy-layerwise-online-standardized-mse] start=$(date -Is) node=$(hostname) target_step=12520"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn exp-native-qwen3-siglip2-naflex-arm-c-copy-layerwise-online-standardized-mse-imagenet-s1
echo "[stage1-c-copy-layerwise-online-standardized-mse] end=$(date -Is)"
