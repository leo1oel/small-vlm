#!/usr/bin/env bash
#SBATCH --job-name=k16-route-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-arm-c-copy-k16-handoff-map-smoke-20260825/audit-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-arm-c-copy-k16-handoff-map-smoke-20260825/audit-%j.log

set -euo pipefail
REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
CHECKPOINT=${K16_AUDIT_CHECKPOINT:?set K16_AUDIT_CHECKPOINT}
OUTPUT=${K16_AUDIT_OUTPUT:?set K16_AUDIT_OUTPUT}
IMAGE=${K16_AUDIT_IMAGE:-/gpfs/datasets/imagenet/ILSVRC/Data/CLS-LOC/val/ILSVRC2012_val_00042014.JPEG}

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

python -u devtools/audit_k16_handoff_route.py "$CHECKPOINT" \
  --image "$IMAGE" \
  --output "$OUTPUT"
