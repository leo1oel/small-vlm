#!/usr/bin/env bash
#SBATCH --job-name=e6-cuts
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --array=0-2

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
EVAL_SET=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set
ARMS=(control conditional external)
CHECKPOINTS=(
  "$ROOT/caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full/checkpoint-22667"
  "$ROOT/caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full/checkpoint-22667"
  "$ROOT/caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667"
)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
CHECKPOINT=${CHECKPOINTS[$SLURM_ARRAY_TASK_ID]}
OUTPUT=${OUTPUT_ROOT:-$REPO/artifacts/e6-caption-cuts-20260923}/$ARM.json

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$(dirname "$OUTPUT")"
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID node=$(hostname) arm=$ARM start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -u devtools/e6_caption_cuts.py --arm "$ARM" --checkpoint "$CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" --output "$OUTPUT"
echo "end=$(date --iso-8601=seconds) output=$OUTPUT"
