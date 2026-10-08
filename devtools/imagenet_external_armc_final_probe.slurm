#!/usr/bin/env bash
#SBATCH --job-name=ext-armc-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/ext-armc-probe-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/ext-armc-probe-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN_DIR=$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m
OUTPUT_DIR=$RUN_DIR/eval/final-vision/imagenet-attentive-native-hidden
RESULT=$OUTPUT_DIR/results.json

if [[ -s "$RESULT" ]]; then
  echo "existing result: $RESULT"
  exit 0
fi

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUTPUT_DIR"
torchrun --standalone --nproc_per_node=4 \
  devtools/imagenet_vision_distill_probe.py "$RUN_DIR" \
  --step 22667 \
  --imagenet-root /gpfs/datasets/imagenet \
  --output-dir "$OUTPUT_DIR" \
  --representations native_hidden \
  --results-name results.json \
  --state-name attentive_state.pt \
  --epochs 1 \
  --batch-size 128 \
  --val-batch-size 128 \
  --gradient-accumulation-steps 8 \
  --lr 1e-3 \
  --weight-decay 0.01 \
  --workers 8 \
  --seed 0

echo "result=$RESULT"
