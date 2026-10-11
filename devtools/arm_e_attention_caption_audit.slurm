#!/usr/bin/env bash
#SBATCH --job-name=arm-e-caption-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:45:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/logs/audit-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828/logs/audit-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
DEFAULT_RUN_ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-attn-copy-continued-distill-20260828
DEFAULT_STAGE1_SOURCE=/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520
RUN_ROOT=${ARM_E_AUDIT_RUN_ROOT:-$DEFAULT_RUN_ROOT}
CHECKPOINT=${ARM_E_AUDIT_CHECKPOINT:-$RUN_ROOT/attempt-2/smoke/checkpoint-3}
EXPECTED_STEP=${ARM_E_AUDIT_EXPECTED_STEP:-3}
OUTPUT=${ARM_E_AUDIT_OUTPUT:-$RUN_ROOT/audits/attempt-2-smoke-step3-route.json}
STAGE1_SOURCE=${ARM_E_AUDIT_STAGE1_SOURCE:-$DEFAULT_STAGE1_SOURCE}
IMAGE=${ARM_E_AUDIT_IMAGE:-/gpfs/datasets/imagenet/ILSVRC/Data/CLS-LOC/val/ILSVRC2012_val_00042014.JPEG}

mkdir -p "$RUN_ROOT/audits" "$RUN_ROOT/logs"
cd "$REPO"
vlm_load_modules
source .venv/bin/activate

export PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u devtools/audit_arm_e_attention_caption.py "$CHECKPOINT" \
  --expected-step "$EXPECTED_STEP" \
  --stage1-source "$STAGE1_SOURCE" \
  --image "$IMAGE" \
  --output "$OUTPUT"
