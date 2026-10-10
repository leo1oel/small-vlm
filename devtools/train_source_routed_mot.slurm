#!/usr/bin/env bash
#SBATCH --job-name=native-source-mot
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-source-routed-mot-20260830/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-source-routed-mot-20260830/logs/train-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-source-routed-mot-20260830/attempt-2
ARM=${1:-}
SCALE=${2:-}

case "$ARM" in
  balanced)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-balanced-mot-caption-full
    ;;
  query-router)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-query-routed-head-mot-caption-full
    ;;
  *)
    echo "usage: sbatch $0 {balanced|query-router} {smoke|resume-smoke|full|resume-full}" >&2
    exit 2
    ;;
esac

RESUME_ARGS=()
case "$SCALE" in
  smoke)
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    OUTPUT="$ROOT/$ARM-smoke"
    ;;
  resume-smoke)
    MAX_STEPS=4
    SAVE_STEPS=4
    MILESTONES='[4]'
    OUTPUT="$ROOT/$ARM-resume-smoke"
    RESUME_ARGS+=("trainer.resume_from_checkpoint=$ROOT/$ARM-smoke/checkpoint-3")
    ;;
  full)
    MAX_STEPS=22667
    SAVE_STEPS=1000
    MILESTONES='[100,500,1000,5000,10000,15000,20000,22667]'
    OUTPUT="$ROOT/$ARM-full"
    ;;
  resume-full)
    if [[ "$ARM" != balanced ]]; then
      echo "resume-full is only needed for the interrupted balanced arm" >&2
      exit 2
    fi
    MAX_STEPS=22667
    SAVE_STEPS=1000
    MILESTONES='[15000,20000,22667]'
    OUTPUT="$ROOT/balanced-resume-14000-mask-memory"
    RESUME_ARGS+=("trainer.resume_from_checkpoint=$ROOT/balanced-full/checkpoint-14000")
    ;;
  *)
    echo "usage: sbatch $0 {balanced|query-router} {smoke|resume-smoke|full|resume-full}" >&2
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
export WANDB_RUN_GROUP=native-arm-e-source-routed-mot
export WANDB_JOB_TYPE=single-pass-reader
export WANDB_NAME="native-arm-e-$ARM-$SCALE"
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$WANDB_DIR"

echo "arm=$ARM scale=$SCALE source=Arm-E-Visual-Attention output=$OUTPUT start=$(date -Is)"
echo "objective=caption CE + existing final-layer Stage-1 retention"
echo "route=single native attention call; no second reader attention and no extra KV cache"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="native-arm-e-$ARM-$SCALE" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  "${RESUME_ARGS[@]}" \
  hydra.run.dir="$OUTPUT/hydra"

echo "end=$(date -Is)"
