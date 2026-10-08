#!/usr/bin/env bash
#SBATCH --job-name=cond-all-depth
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=${ROOT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-conditional-reader-all-depth-retention-20260902}
CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-all-depth-retention-caption-full
SCALE=${1:-}

case "$SCALE" in
  smoke)
    OUTPUT=${OUTPUT:-$ROOT/smoke}
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    WANDB_MODE=disabled
    ;;
  full)
    OUTPUT=${OUTPUT:-$ROOT/full}
    MAX_STEPS=22667
    SAVE_STEPS=1000
    MILESTONES='[100,500,1000,5000,10000,15000,20000,22667]'
    WANDB_MODE=online
    ;;
  *)
    echo "usage: sbatch $0 {smoke|full}" >&2
    exit 2
    ;;
esac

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
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1
export VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=native-arm-e-causal-audit
export WANDB_JOB_TYPE=causal-full-training
export WANDB_NAME="conditional-reader-all-depth-retention-$SCALE"
export WANDB_DIR="$ROOT/wandb"
export WANDB_MODE

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "scale=$SCALE output=$OUTPUT"
echo "architecture=unchanged Arm-E normalized Conditional Reader"
echo "objective=caption CE + uniform all-depth final-SigLIP2 retention"
echo "inference_delta=none parameter_delta=none attention_delta=none"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="conditional-reader-all-depth-retention-$SCALE" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  hydra.run.dir="$OUTPUT/hydra"

echo "end=$(date --iso-8601=seconds)"
