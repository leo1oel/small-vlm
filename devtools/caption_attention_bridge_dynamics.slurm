#!/usr/bin/env bash
#SBATCH --job-name=attn-bridge-dynamics
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/attn-bridge-dynamics-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/attn-bridge-dynamics-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN=$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill
EVAL_SET=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set
OUTPUT=$ROOT/attention-bridge-analysis/training-dynamics

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUTPUT"
python -u devtools/caption_attention_bridge.py \
  --model "step1000=$RUN/checkpoint-1000" \
  --model "step5000=$RUN/checkpoint-5000" \
  --model "step14000=$RUN/checkpoint-14000" \
  --model "step22667=$RUN/checkpoint-22667" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT"
