#!/usr/bin/env bash
#SBATCH --job-name=rev-native-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-reverse-manifold-alternating-20260826/logs/audit-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-reverse-manifold-alternating-20260826/logs/audit-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
CHECKPOINT=${REVERSE_NATIVE_AUDIT_CHECKPOINT:?set REVERSE_NATIVE_AUDIT_CHECKPOINT}
OUTPUT=${REVERSE_NATIVE_AUDIT_OUTPUT:?set REVERSE_NATIVE_AUDIT_OUTPUT}
EXPECTED_STEP=${REVERSE_NATIVE_AUDIT_STEP:?set REVERSE_NATIVE_AUDIT_STEP}
IMAGE=${REVERSE_NATIVE_AUDIT_IMAGE:-/gpfs/datasets/imagenet/ILSVRC/Data/CLS-LOC/val/ILSVRC2012_val_00042014.JPEG}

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

python -u devtools/audit_reverse_native_alignment.py "$CHECKPOINT" \
  --image "$IMAGE" \
  --output "$OUTPUT" \
  --expected-step "$EXPECTED_STEP"
