#!/usr/bin/env bash
#SBATCH --job-name=conditional-gated-full
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/conditional-gated-full-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/conditional-gated-full-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831
OUTPUT="$ROOT/conditional-image-reader-query-gated-full"
CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-query-gated-caption-full

mkdir -p "$ROOT/logs" "$OUTPUT" "$ROOT/wandb"
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1
export VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=native-arm-e-single-pass-output-readers
export WANDB_JOB_TYPE=full-training
export WANDB_NAME=native-arm-e-conditional-image-reader-query-gated-full
export WANDB_DIR="$ROOT/wandb"

echo "arm=conditional-image-reader-query-gated scale=full source=Arm-E-Visual-Attention"
echo "output=$OUTPUT start=$(date -Is)"
echo "objective=caption CE + existing final-layer Stage-1 retention"
echo "schedule=matched baseline cosine with 3% warmup; fresh Stage-1 initialization"
echo "route=all-layer conditional reader + dense identity-initialized query/head gate"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  hydra.run.dir="$OUTPUT/hydra"

echo "end=$(date -Is)"
