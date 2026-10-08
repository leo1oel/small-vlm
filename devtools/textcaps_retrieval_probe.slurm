#!/usr/bin/env bash
#SBATCH --job-name=textcaps-retrieval
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/textcaps-retrieval-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/textcaps-retrieval-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CHECKPOINT="$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-qk-lora-r32-layerwise/checkpoint-12520"
DATA=/gpfs/scrubbed/jiawei/datasets/textcaps-lmms
OUT="$ROOT/eval-siglip2-naflex-arm-c-copy-qk-lora-r32-layerwise-step12520/textcaps-retrieval-attentive"

cd "$REPO"
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MALLOC_ARENA_MAX=2
mkdir -p "$OUT" "$ROOT/logs"

echo "[textcaps-retrieval] start=$(date -Is) node=$(hostname)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
torchrun --standalone --nproc_per_node=4 \
  devtools/textcaps_retrieval_probe.py "$CHECKPOINT" \
  --dataset-root "$DATA" \
  --output-dir "$OUT" \
  --epochs 5 \
  --batch-size 128 \
  --eval-batch-size 128 \
  --lr 1e-3 \
  --weight-decay 0.01 \
  --workers 8 \
  --seed 0
echo "[textcaps-retrieval] end=$(date -Is)"
