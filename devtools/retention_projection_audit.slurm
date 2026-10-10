#!/usr/bin/env bash
#SBATCH --job-name=retention-projection
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/retention-projection-20260914/logs/%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/retention-projection-20260914/logs/%A-%a.err

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src:$REPO/devtools"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
steps=(12000 22667)
step=${steps[$SLURM_ARRAY_TASK_ID]}
"$REPO/.venv/bin/python" -u "$REPO/devtools/retention_projection_audit.py" \
  --checkpoint "$ROOT/caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full/checkpoint-$step" \
  --output "$ROOT/retention-projection-20260914/step-$step.json"
