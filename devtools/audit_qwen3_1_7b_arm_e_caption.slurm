#!/usr/bin/env bash
#SBATCH --job-name=audit-cap17b
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-1.7b-arm-e-four-arm-20260904/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-1.7b-arm-e-four-arm-20260904/logs/%x-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-1.7b-arm-e-four-arm-20260904
SOURCE=/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b/checkpoint-12520
IMAGE=/gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg
ARM=${1:-}

case "$ARM" in
  external|native-ce|native-retention|conditional) ;;
  *)
    echo "usage: sbatch $0 {external|native-ce|native-retention|conditional}" >&2
    exit 2
    ;;
esac

CHECKPOINT="$ROOT/$ARM/resume-smoke-corrected/checkpoint-3"
REFERENCE="$ROOT/$ARM/smoke-corrected/checkpoint-3"
OUTPUT="$ROOT/$ARM/audits/smoke-resume-route.json"
for path in "$SOURCE/model.safetensors" "$IMAGE" "$CHECKPOINT/trainer_state.json" "$REFERENCE/trainer_state.json"; do
  if [[ ! -f "$path" ]]; then
    echo "required input is missing: $path" >&2
    exit 1
  fi
done

mkdir -p "$ROOT/logs" "$(dirname "$OUTPUT")"
cd "$REPO"
if [[ ! -x "${LMOD_CMD:-}" && -x /opt/ohpc/admin/lmod/lmod/libexec/lmod ]]; then
  export LMOD_CMD=/opt/ohpc/admin/lmod/lmod/libexec/lmod
  export LMOD_SETTARG_CMD=:
fi
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -u devtools/audit_qwen3_1_7b_arm_e_caption.py \
  --arm "$ARM" \
  --checkpoint "$CHECKPOINT" \
  --reference-checkpoint "$REFERENCE" \
  --stage1-source "$SOURCE" \
  --image "$IMAGE" \
  --expected-step 3 \
  --output "$OUTPUT"
