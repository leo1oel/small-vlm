#!/usr/bin/env bash
#SBATCH --job-name=arm-e-sharedk-cap
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=16:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-shared-text-k-20260904/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-shared-text-k-20260904/logs/train-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-shared-text-k-20260904
SOURCE=/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-shared-text-k-layerwise/checkpoint-12520
CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-shared-text-k-layerwise-continued-distill-caption-full
MODE=${1:-}

case "$MODE" in
  smoke)
    OUTPUT="$ROOT/smoke"
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    ;;
  full)
    OUTPUT="$ROOT/full"
    MAX_STEPS=22667
    SAVE_STEPS=1000
    MILESTONES='[100,500,1000,5000,10000,15000,20000,22667]'
    ;;
  *)
    echo "usage: sbatch $0 {smoke|full}" >&2
    exit 2
    ;;
esac

for artifact in model.safetensors vision_distill_config.json trainer_state.json; do
  if [[ ! -s "$SOURCE/$artifact" ]]; then
    echo "incomplete Stage-1 source: $SOURCE/$artifact" >&2
    exit 1
  fi
done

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

echo "Shared-Key ARM-E strict-native caption run"
echo "mode=$MODE source=$SOURCE output=$OUTPUT max_steps=$MAX_STEPS"
echo "visual path: Stage-1 image Q/V/O + shared text K; no visual FFN/norm/tower"
echo "objectives: caption CE + final-layer continued Stage-1 retention"

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="native-arm-e-shared-text-k-layerwise-$MODE-20260904" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  hydra.run.dir="$OUTPUT/hydra"
