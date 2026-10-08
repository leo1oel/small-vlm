#!/usr/bin/env bash
#SBATCH --job-name=l28-gain-caption
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --array=0-3%4
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/l28-gain-caption-%A-%a.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/l28-gain-caption-%A-%a.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CHECKPOINT=$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667
EVAL_SET=$ROOT/caption-interface-analysis/coco-karpathy-test-128-seed20260818
OUTPUT_ROOT=${OUTPUT_ROOT:-$ROOT/caption-interface-analysis/l28-image-gain-generation-v1}
MAX_SAMPLES=${MAX_SAMPLES:-128}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-32}
GAINS=(1 4 8 16)

gain=${GAINS[$SLURM_ARRAY_TASK_ID]}
output=$OUTPUT_ROOT/gain-$gain.json
if [[ -s "$output" ]]; then
  echo "existing result: $output"
  exit 0
fi

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUTPUT_ROOT"
python -u devtools/eval_l28_image_gain_generation.py \
  --checkpoint "$CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output "$output" \
  --gain "$gain" \
  --max-samples "$MAX_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS"
