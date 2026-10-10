#!/usr/bin/env bash
#SBATCH --job-name=onepass-reader-bench
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/benchmark-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/benchmark-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831
IMAGE=/gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg
BASELINE=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full/checkpoint-22667
MULTIMODAL=${MULTIMODAL:-$ROOT/multimodal-text-o-smoke/checkpoint-3}
CONDITIONAL=${CONDITIONAL:-$ROOT/conditional-image-reader-smoke/checkpoint-3}
MULTIMODAL_NAME=${MULTIMODAL_NAME:-multimodal-text-o}
CONDITIONAL_NAME=${CONDITIONAL_NAME:-conditional-image-reader}
OUTPUT=${OUTPUT:-$ROOT/smoke-inference-benchmark.json}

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
export WANDB_MODE=disabled

python -u devtools/benchmark_native_reader_inference.py \
  --model "arm-e=$BASELINE" \
  --model "$MULTIMODAL_NAME=$MULTIMODAL" \
  --model "$CONDITIONAL_NAME=$CONDITIONAL" \
  --image "$IMAGE" \
  --output "$OUTPUT" \
  --max-new-tokens 64 \
  --warmup-runs 2 \
  --measured-runs 5
