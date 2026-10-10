#!/usr/bin/env bash
#SBATCH --job-name=reader-infer-bench
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-reader-final-comparison-20260829/logs/inference-benchmark-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-reader-final-comparison-20260829/logs/inference-benchmark-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-reader-final-comparison-20260829
IMAGE=/gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg
ARM_E=${ARM_E:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full/checkpoint-22667}
FULL=${FULL:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-separate-image-reader-20260829/integrated-full/checkpoint-22667}
LIGHT=${LIGHT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-shared-projection-image-reader-20260829/full/checkpoint-22667}
FUSION=${FUSION:-}
PLACEMENT=${PLACEMENT:-}
OUTPUT=${OUTPUT:-$ROOT/inference_benchmark.json}

mkdir -p "$ROOT/logs"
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

MODEL_ARGS=(
  --model "arm-e=$ARM_E"
  --model "full-reader=$FULL"
  --model "shared-projection-reader=$LIGHT"
)
if [[ -n "$FUSION" ]]; then
  MODEL_ARGS+=(--model "fusion-bottleneck-l15-l20=$FUSION")
fi
if [[ -n "$PLACEMENT" ]]; then
  MODEL_ARGS+=(--model "placement-only-l15-l20=$PLACEMENT")
fi

python -u devtools/benchmark_native_reader_inference.py \
  "${MODEL_ARGS[@]}" \
  --image "$IMAGE" \
  --output "$OUTPUT" \
  --max-new-tokens 64 \
  --warmup-runs 2 \
  --measured-runs 5
