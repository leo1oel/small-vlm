#!/usr/bin/env bash
#SBATCH --job-name=armc-feature-space
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-interface-analysis/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-interface-analysis/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
STAGE1=${STAGE1:-$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c/checkpoint-12520}
EXTERNAL=${EXTERNAL:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}
INTEGRATED=${INTEGRATED:-$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/internal-feature-space-paired-final}
NUM_IMAGES=${NUM_IMAGES:-1536}
FIT_IMAGES=${FIT_IMAGES:-1280}
BATCH_SIZE=${BATCH_SIZE:-16}
SAMPLES_PER_IMAGE=${SAMPLES_PER_IMAGE:-4}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env
set +a

export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled

mkdir -p "$ROOT/caption-interface-analysis"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u devtools/caption_internal_feature_space.py \
  --stage1-checkpoint "$STAGE1" \
  --external-checkpoint "$EXTERNAL" \
  --integrated-checkpoint "$INTEGRATED" \
  --imagenet-root /gpfs/datasets/imagenet \
  --output-dir "$OUTPUT" \
  --num-images "$NUM_IMAGES" \
  --fit-images "$FIT_IMAGES" \
  --batch-size "$BATCH_SIZE" \
  --workers 8 \
  --samples-per-image "$SAMPLES_PER_IMAGE"

echo "end=$(date --iso-8601=seconds)"
