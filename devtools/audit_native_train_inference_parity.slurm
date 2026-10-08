#!/usr/bin/env bash
#SBATCH --job-name=native-parity
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/native-code-audit-20260826/logs/audit-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/native-code-audit-20260826/logs/audit-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
CHECKPOINT=${NATIVE_AUDIT_CHECKPOINT:?set NATIVE_AUDIT_CHECKPOINT}
IMAGE=${NATIVE_AUDIT_IMAGE:?set NATIVE_AUDIT_IMAGE}
CAPTION=${NATIVE_AUDIT_CAPTION:?set NATIVE_AUDIT_CAPTION}
OUTPUT=${NATIVE_AUDIT_OUTPUT:?set NATIVE_AUDIT_OUTPUT}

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
mkdir -p "$(dirname "$OUTPUT")" /gpfs/scrubbed/jiawei/vision-distill-stage1/native-code-audit-20260826/logs

python -u devtools/audit_native_train_inference_parity.py "$CHECKPOINT" \
  --image "$IMAGE" \
  --caption "$CAPTION" \
  --output "$OUTPUT"
