#!/usr/bin/env bash
#SBATCH --job-name=audit-source-mot
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-source-routed-mot-20260830/logs/audit-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-source-routed-mot-20260830/logs/audit-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-source-routed-mot-20260830/attempt-2
ARM=${1:-}
IMAGE=/gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg
BASE=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full/checkpoint-22667
EXPECTED_STEP=${SOURCE_MOT_EXPECTED_STEP:-4}

case "$ARM" in
  balanced)
    MODE=balanced
    ;;
  query-router)
    MODE=query_router
    ;;
  *)
    echo "usage: sbatch $0 {balanced|query-router}" >&2
    exit 2
    ;;
esac
CHECKPOINT=${SOURCE_MOT_CHECKPOINT:-$ROOT/$ARM-resume-smoke/checkpoint-4}
OUTPUT=${SOURCE_MOT_OUTPUT:-$ROOT/audits/$ARM}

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
export WANDB_MODE=disabled

python -u devtools/audit_source_routed_attention.py "$CHECKPOINT" \
  --mode "$MODE" \
  --image "$IMAGE" \
  --expected-step "$EXPECTED_STEP" \
  --output "$OUTPUT/route.json"

python -u devtools/benchmark_native_reader_inference.py \
  --model "arm-e=$BASE" \
  --model "$ARM=$CHECKPOINT" \
  --image "$IMAGE" \
  --output "$OUTPUT/inference_benchmark.json" \
  --max-new-tokens 32 \
  --warmup-runs 1 \
  --measured-runs 2
