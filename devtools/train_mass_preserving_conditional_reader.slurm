#!/usr/bin/env bash
#SBATCH --job-name=mass-reader
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-mass-preserving-reader-20260902/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-mass-preserving-reader-20260902/logs/train-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-mass-preserving-reader-20260902
CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-mass-preserving-caption-full
SCALE=${1:-}

case "$SCALE" in
  smoke)
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    ;;
  full)
    MAX_STEPS=22667
    SAVE_STEPS=1000
    MILESTONES='[100,500,1000,5000,10000,15000,20000,22667]'
    ;;
  *)
    echo "usage: sbatch $0 {smoke|full}" >&2
    exit 2
    ;;
esac

OUTPUT="$ROOT/conditional-image-reader-mass-preserving-$SCALE"
mkdir -p "$ROOT/logs" "$ROOT/wandb" "$OUTPUT"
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
export WANDB_RUN_GROUP=native-arm-e-mass-preserving-reader
export WANDB_JOB_TYPE=full-training
export WANDB_NAME="native-arm-e-mass-preserving-reader-$SCALE"
export WANDB_DIR="$ROOT/wandb"

echo "arm=mass-preserving-conditional-reader scale=$SCALE source=Arm-E-Visual-Attention"
echo "output=$OUTPUT start=$(date -Is)"
echo "objective=caption CE + existing final-layer Stage-1 retention"
echo "route=one mixed softmax; independent O receives the unnormalized image numerator"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="native-arm-e-mass-preserving-reader-$SCALE" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  hydra.run.dir="$OUTPUT/hydra"

echo "end=$(date -Is)"
