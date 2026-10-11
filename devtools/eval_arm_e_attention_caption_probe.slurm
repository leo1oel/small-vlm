#!/usr/bin/env bash
#SBATCH --job-name=arm-e-caption-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/logs/probe-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/logs/probe-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
RUN_DIR=${ARM_E_PROBE_RUN_DIR:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full}
STEP=${ARM_E_PROBE_STEP:-22667}
OUTPUT=${ARM_E_PROBE_OUTPUT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/final-eval/imagenet-lm-layer-probe}

cd "$REPO"
vlm_load_modules
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUTPUT"

torchrun --standalone --nproc_per_node=4 \
  devtools/imagenet_vision_distill_probe.py "$RUN_DIR" \
  --step "$STEP" \
  --imagenet-root /gpfs/datasets/imagenet \
  --output-dir "$OUTPUT" \
  --all-lm-image-layers \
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
