#!/bin/bash
#SBATCH --job-name=e2-language
#SBATCH --partition=gpu-h200-mig
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/projects/krishna/jiaweigu/small-vlm/artifacts/e2-language-%A_%a.log
#SBATCH --array=0-2
set -euo pipefail
ROOT=/gpfs/projects/krishna/jiaweigu/small-vlm
STAGE=/gpfs/scrubbed/jiawei/vision-distill-stage1
cd "$ROOT"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
case "$SLURM_ARRAY_TASK_ID" in
  0) tag=base; checkpoint=() ;;
  1) tag=full-trunk-arm-a; checkpoint=(--checkpoint "$STAGE/campaign-siglip2-naflex-imagenet-10ep-arm-a/checkpoint-12520") ;;
  2) tag=private-visual-attention; checkpoint=(--checkpoint "$STAGE/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise/checkpoint-12520" --verify-base-identity --inspect-only) ;;
esac
PYTHONPATH="$ROOT/src" .venv/bin/python devtools/e2_language_preservation.py \
  --tag "$tag" --output "${OUTPUT_ROOT:-artifacts}/e2-language-$tag.json" \
  --task-limit "${TASK_LIMIT:-200}" --max-ppl-tokens "${MAX_PPL_TOKENS:-32768}" \
  "${checkpoint[@]}"
