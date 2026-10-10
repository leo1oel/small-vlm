#!/usr/bin/env bash
#SBATCH --job-name=onepass-reader-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/audit-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/audit-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=${ROOT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831}
ARM=${1:-}
STEP=${2:-3}
EXTRA_ARGS=()

case "$ARM" in
  multimodal-text-o)
    MODE=multimodal_text_o
    ;;
  conditional-image-reader)
    MODE=conditional_image_reader
    ;;
  conditional-image-reader-query-gated)
    MODE=conditional_image_reader
    EXTRA_ARGS+=(--expect-conditional-query-gate)
    ;;
  conditional-image-reader-mass-preserving)
    MODE=conditional_image_reader
    EXTRA_ARGS+=(--expect-preserve-image-mass)
    ;;
  *)
    echo "usage: sbatch $0 {multimodal-text-o|conditional-image-reader|conditional-image-reader-query-gated|conditional-image-reader-mass-preserving} [step]" >&2
    exit 2
    ;;
esac
if [[ ${EXPECT_ALL_LAYER_RETENTION:-0} == 1 ]]; then
  EXTRA_ARGS+=(--expect-all-layer-retention)
fi

CHECKPOINT=${CHECKPOINT:-$ROOT/$ARM-smoke/checkpoint-$STEP}
OUTPUT=${OUTPUT:-$ROOT/$ARM-smoke/audit-step$STEP.json}
IMAGE=/gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLM_DISABLE_CUDNN_SDPA=1
export WANDB_MODE=disabled

python -u devtools/audit_source_routed_attention.py "$CHECKPOINT" \
  --mode "$MODE" \
  --image "$IMAGE" \
  --expected-step "$STEP" \
  --output "$OUTPUT" \
  "${EXTRA_ARGS[@]}"
