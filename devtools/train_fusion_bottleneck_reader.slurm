#!/usr/bin/env bash
#SBATCH --job-name=fusion-bottleneck
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-fusion-bottleneck-20260830/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-fusion-bottleneck-20260830/logs/train-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-fusion-bottleneck-20260830
CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-fusion-bottleneck-l15-l20-caption-full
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

OUTPUT="$ROOT/l15-l20-$SCALE-${SLURM_JOB_ID}"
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
export WANDB_RUN_GROUP=native-fusion-bottleneck
export WANDB_JOB_TYPE=fusion-bottleneck
export WANDB_NAME="native-arm-e-fusion-bottleneck-l15-l20-$SCALE"
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$WANDB_DIR"

echo "scale=$SCALE reader_layers=15-20 output=$OUTPUT start=$(date -Is)"
echo "route=native self-attention blocks text-to-image in L1-L28; separate reader is sole read path in L15-L20"
echo "objective=caption CE + final-layer Stage-1 retention; no shuffled-image or patch/global auxiliary loss"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="native-arm-e-fusion-bottleneck-l15-l20-$SCALE" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  hydra.run.dir="$OUTPUT/hydra"

echo "end=$(date -Is)"
