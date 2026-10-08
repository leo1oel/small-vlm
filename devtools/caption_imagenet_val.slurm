#!/usr/bin/env bash
#SBATCH --job-name=caption-val4k
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-siglip2-naflex-arm-c-1m/eval/checkpoint-4000/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-siglip2-naflex-arm-c-1m/eval/checkpoint-4000/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
RUN="${CAPTION_IMAGENET_RUN:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-siglip2-naflex-arm-c-1m}"
CHECKPOINT="${CAPTION_IMAGENET_CHECKPOINT:-$RUN/checkpoint-4000}"
OUTPUT="${CAPTION_IMAGENET_OUTPUT:-$RUN/eval/checkpoint-4000}"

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

python -u devtools/caption_imagenet_val.py "$CHECKPOINT" \
  --imagenet-root /gpfs/datasets/imagenet \
  --output-dir "$OUTPUT"
