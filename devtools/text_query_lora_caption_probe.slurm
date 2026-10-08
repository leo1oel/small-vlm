#!/usr/bin/env bash
#SBATCH --job-name=armc-text-q-lora
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=350G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/armc-text-q-lora-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/armc-text-q-lora-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
BASE=${VLM_TEXT_QUERY_BASE_CKPT:-$ROOT/caption-arm-c-language-anchor-prealign-long-3000/checkpoint-1500}
CONFIG=${VLM_TEXT_QUERY_CONFIG:-exp-native-qwen3-siglip2-naflex-arm-c-text-query-lora-caption}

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
export DS_SKIP_CUDA_CHECK=1
export VLM_TEXT_QUERY_BASE_CKPT="$BASE"
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=armc-caption-interface-analysis
export WANDB_JOB_TYPE=text-query-lora-probe
export WANDB_NAME=${WANDB_NAME:-armc-text-query-lora-r8-probe200}
export WANDB_RUN_ID=${WANDB_RUN_ID:-armctextquerylorar8probe200-20260816}
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$WANDB_DIR" "$ROOT/logs"

echo "[text-query-lora] start=$(date -Is) node=$(hostname) base=$BASE config=$CONFIG"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 2 \
  -m vlm -cn "$CONFIG"
echo "[text-query-lora] end=$(date -Is)"
