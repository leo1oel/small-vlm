#!/usr/bin/env bash
#SBATCH --job-name=e5-handoff-l1-l14
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=00:20:00
#SBATCH --array=0-2%3
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/capeval/analysis/reader-handoff-e5-20260923/%x-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/capeval/analysis/reader-handoff-e5-20260923/%x-%A-%a.out

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
OUT="${OUTPUT_ROOT:-$ROOT/capeval/analysis/reader-handoff-e5-20260923}"
LABELS=(control conditional external)
CHECKPOINTS=(
  "$ROOT/caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full/checkpoint-22667"
  "$ROOT/caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full/checkpoint-22667"
  "$ROOT/caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667"
)
label=${LABELS[$SLURM_ARRAY_TASK_ID]}
checkpoint=${CHECKPOINTS[$SLURM_ARRAY_TASK_ID]}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

mkdir -p "$OUT/$label"
echo "node=$(hostname) job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
.venv/bin/python -u devtools/reader_handoff_audit.py \
  --checkpoint "$checkpoint" \
  --output "$OUT/$label" \
  --capture-layers "${CAPTURE_LAYERS:-1-14}" \
  --batch-size 16 \
  --workers 1
echo "end=$(date --iso-8601=seconds)"
