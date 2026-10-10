#!/usr/bin/env bash
#SBATCH --job-name=native-image-reader
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=16:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-separate-image-reader-20260829/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-separate-image-reader-20260829/logs/train-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-separate-image-reader-20260829
BASE=${VLM_SEPARATE_READER_BASE_CKPT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full/checkpoint-22667}
MODE=${1:-}

case "$MODE" in
  smoke)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-separate-image-reader-calibration
    OUTPUT="$ROOT/smoke"
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    ;;
  calibration)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-separate-image-reader-calibration
    OUTPUT="$ROOT/calibration"
    MAX_STEPS=500
    SAVE_STEPS=100
    MILESTONES='[25,100,300,500]'
    ;;
  integrated-smoke)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-separate-image-reader-caption-full
    OUTPUT="$ROOT/integrated-smoke"
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    ;;
  integrated-full)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-separate-image-reader-caption-full
    OUTPUT="$ROOT/integrated-full"
    MAX_STEPS=22667
    SAVE_STEPS=1000
    MILESTONES='[100,500,1000,5000,10000,15000,20000,22667]'
    ;;
  *)
    echo "usage: sbatch $0 {smoke|calibration|integrated-smoke|integrated-full}" >&2
    exit 2
    ;;
esac

mkdir -p "$ROOT/logs" "$OUTPUT"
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
export VLM_SEPARATE_READER_BASE_CKPT="$BASE"
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=native-separate-image-reader
export WANDB_JOB_TYPE=reader-calibration
export WANDB_NAME="native-arm-e-separate-image-reader-$MODE"
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$WANDB_DIR"

if [[ "$MODE" == integrated-* ]]; then
  echo "mode=$MODE source=Arm-E-Stage-1-transplant output=$OUTPUT start=$(date -Is)"
else
  echo "mode=$MODE base=$BASE output=$OUTPUT start=$(date -Is)"
fi
echo "route=unchanged Arm-E + all-layer image-only softmax/norm/K/V/zero-init-O"
if [[ "$MODE" == integrated-* ]]; then
  echo "objective=caption CE + final-layer Stage-1 retention; full native co-adaptation"
else
  echo "objective=caption CE only; native writer and language path frozen"
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="native-arm-e-separate-image-reader-$MODE" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  hydra.run.dir="$OUTPUT/hydra"

echo "end=$(date -Is)"
