#!/usr/bin/env bash
#SBATCH --job-name=pure-r512-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:45:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-pure-visual-rslora-r512-only-20260904/logs/audit-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-pure-visual-rslora-r512-only-20260904/logs/audit-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-pure-visual-rslora-r512-only-20260904
SOURCE=/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-pure-lora-r512/checkpoint-12520
VARIANT=${1:-smoke}
CHECKPOINT="$ROOT/$VARIANT/checkpoint-3"
OUTPUT="$ROOT/audits/$VARIANT-step3-route.json"
IMAGE=/gpfs/datasets/imagenet/ILSVRC/Data/CLS-LOC/val/ILSVRC2012_val_00042014.JPEG

mkdir -p "$ROOT/audits" "$ROOT/logs"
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

python -u devtools/audit_pure_visual_lora_caption.py "$CHECKPOINT" \
  --expected-step 3 \
  --stage1-source "$SOURCE" \
  --image "$IMAGE" \
  --output "$OUTPUT"
