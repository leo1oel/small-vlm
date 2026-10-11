#!/usr/bin/env bash
#SBATCH --job-name=arm-e-key-gauge
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-causal-audit-20260903/key-gauge/slurm-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-causal-audit-20260903/key-gauge/slurm-%j.log

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
OUT=$ROOT/caption-native-arm-e-causal-audit-20260903/key-gauge/results.json
cd "$REPO"
vlm_load_modules
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
python -u devtools/caption_arm_e_key_gauge.py \
  --checkpoint "$ROOT/caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full/checkpoint-22667" \
  --stage1-source "$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520" \
  --external-reference "$ROOT/caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667" \
  --eval-set-dir /gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set \
  --output "$OUT"
