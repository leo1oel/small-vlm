#!/usr/bin/env bash
#SBATCH --job-name=cond-reader-causal
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=${ROOT:-/gpfs/scrubbed/jiawei/vision-distill-stage1}
CHECKPOINT=${CHECKPOINT:-$ROOT/caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full/checkpoint-22667}
EVAL_SET=${EVAL_SET:-$ROOT/../vision-transplant-caption/eval/functionality-set}
TARGET_MANIFEST=${TARGET_MANIFEST:-$REPO/artifacts/caption-audits/functionality12-manual-regions.json}
OUTPUT=${OUTPUT:-$ROOT/caption-native-arm-e-causal-audit-20260902/conditional-reader-causal/results.json}
LAYERS=${LAYERS:-1,8,15,22,28}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$(dirname "$OUTPUT")"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "checkpoint=$CHECKPOINT output=$OUTPUT layers=$LAYERS"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -u devtools/caption_conditional_reader_causal_audit.py \
  --checkpoint "$CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --target-manifest "$TARGET_MANIFEST" \
  --output "$OUTPUT" \
  --layers "$LAYERS"
echo "end=$(date --iso-8601=seconds)"
