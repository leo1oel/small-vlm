#!/usr/bin/env bash
#SBATCH --job-name=l28-gain-score
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/l28-gain-score-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/l28-gain-score-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
EVAL_SET=$ROOT/caption-interface-analysis/coco-karpathy-test-128-seed20260818
STAGE1=$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c/checkpoint-12520
RESULT_ROOT=$ROOT/caption-interface-analysis/l28-image-gain-generation-v1
OUTPUT=$RESULT_ROOT/siglip2-semantic-scores.json

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -u devtools/score_l28_image_gain_generation.py \
  --eval-set-dir "$EVAL_SET" \
  --stage1-checkpoint "$STAGE1" \
  --result gain-1="$RESULT_ROOT/gain-1.json" \
  --result gain-4="$RESULT_ROOT/gain-4.json" \
  --result gain-8="$RESULT_ROOT/gain-8.json" \
  --result gain-16="$RESULT_ROOT/gain-16.json" \
  --output "$OUTPUT"
