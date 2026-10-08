#!/usr/bin/env bash
#SBATCH --job-name=caption-attn-bridge
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-attn-bridge-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-attn-bridge-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
INTEGRATED=${INTEGRATED:-$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667}
STANDALONE=${STANDALONE:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}
INTEGRATED_LABEL=${INTEGRATED_LABEL:-continued}
STANDALONE_LABEL=${STANDALONE_LABEL:-standalone}
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
OUTPUT=${OUTPUT:-$ROOT/attention-bridge-analysis/final-recap}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUTPUT"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -u devtools/caption_attention_bridge.py \
  --model "$INTEGRATED_LABEL=$INTEGRATED" \
  --model "$STANDALONE_LABEL=$STANDALONE" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT"
echo "end=$(date --iso-8601=seconds)"
