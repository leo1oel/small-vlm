#!/usr/bin/env bash
#SBATCH --job-name=caption-mature-kv
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-mature-kv-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-mature-kv-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
ENCODER_CHECKPOINT=${ENCODER_CHECKPOINT:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}
INTEGRATED_CHECKPOINT=${INTEGRATED_CHECKPOINT:-$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667}
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/mature-kv-clamp-fixed12/results.json}
MAX_SAMPLES=${MAX_SAMPLES:-12}
MAX_TARGET_TOKENS=${MAX_TARGET_TOKENS:-64}
SINGLE_LAYER_SCAN=${SINGLE_LAYER_SCAN:-0}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled

mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
EXTRA_ARGS=()
if [[ "$SINGLE_LAYER_SCAN" == "1" ]]; then
  EXTRA_ARGS+=(--single-layer-scan)
fi
python -u devtools/caption_mature_kv_clamp.py \
  --encoder-checkpoint "$ENCODER_CHECKPOINT" \
  --integrated-checkpoint "$INTEGRATED_CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output "$OUTPUT" \
  --max-samples "$MAX_SAMPLES" \
  --max-target-tokens "$MAX_TARGET_TOKENS" \
  "${EXTRA_ARGS[@]}"
echo "end=$(date --iso-8601=seconds)"
