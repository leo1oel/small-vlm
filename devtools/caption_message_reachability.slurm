#!/usr/bin/env bash
#SBATCH --job-name=caption-msg-oracle
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-msg-oracle-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-msg-oracle-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
STUDENT=${STUDENT:-$ROOT/caption-arm-c-language-anchor-prealign-long-3000/checkpoint-1500}
TEACHER=${TEACHER:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/message-reachability/results.json}
MAX_SAMPLES=${MAX_SAMPLES:-2}
MAX_QUERIES=${MAX_QUERIES:-4}
STEPS=${STEPS:-150}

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

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
python -u devtools/caption_message_reachability.py \
  --student "$STUDENT" \
  --teacher "$TEACHER" \
  --eval-set-dir "$EVAL_SET" \
  --output "$OUTPUT" \
  --max-samples "$MAX_SAMPLES" \
  --max-queries "$MAX_QUERIES" \
  --steps "$STEPS"
echo "end=$(date --iso-8601=seconds)"
