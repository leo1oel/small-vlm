#!/usr/bin/env bash
#SBATCH --job-name=native-onepass-reader
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/train-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831
ARM=${1:-}
SCALE=${2:-}

case "$ARM" in
  multimodal-text-o)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-multimodal-text-o-caption-pilot
    ;;
  conditional-image-reader)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-caption-pilot
    ;;
  conditional-image-reader-query-gated)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-query-gated-caption-full
    ;;
  *)
    echo "usage: sbatch $0 {multimodal-text-o|conditional-image-reader|conditional-image-reader-query-gated} {smoke|pilot}" >&2
    exit 2
    ;;
esac

case "$SCALE" in
  smoke)
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    OUTPUT="$ROOT/$ARM-smoke"
    ;;
  pilot)
    MAX_STEPS=1000
    SAVE_STEPS=500
    MILESTONES='[100,500,1000]'
    OUTPUT="$ROOT/$ARM-pilot"
    ;;
  *)
    echo "usage: sbatch $0 {multimodal-text-o|conditional-image-reader|conditional-image-reader-query-gated} {smoke|pilot}" >&2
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
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=native-arm-e-single-pass-output-readers
export WANDB_JOB_TYPE=mechanism-pilot
export WANDB_NAME="native-arm-e-$ARM-$SCALE"
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$WANDB_DIR"

echo "arm=$ARM scale=$SCALE source=Arm-E-Visual-Attention output=$OUTPUT start=$(date -Is)"
echo "objective=caption CE + existing final-layer Stage-1 retention"
echo "route=one QK/softmax execution and one KV cache per decoder layer"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="native-arm-e-$ARM-$SCALE" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  hydra.run.dir="$OUTPUT/hydra"

echo "end=$(date -Is)"
