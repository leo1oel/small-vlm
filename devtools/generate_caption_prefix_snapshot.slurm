#!/usr/bin/env bash
#SBATCH --job-name=caption-prefix-snapshot
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
CHECKPOINT="${CAPTION_SNAPSHOT_CHECKPOINT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-arm-c-read-token-r64-intervention-kl-prealign-300/checkpoint-200}"
TRAIN_CONFIG="${CAPTION_SNAPSHOT_TRAIN_CONFIG:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-arm-c-read-token-r64-intervention-kl-prealign-300/hydra/.hydra/config.yaml}"
OUTPUT="${CAPTION_SNAPSHOT_OUTPUT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-arm-c-read-token-r64-snapshot-dagger/prefix-snapshot.jsonl}"
MAX_SAMPLES="${CAPTION_SNAPSHOT_MAX_SAMPLES:-2400}"
MAX_TOKENS="${CAPTION_SNAPSHOT_MAX_TOKENS:-32}"

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env
set +a

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
export WANDB_MODE=disabled
mkdir -p "$(dirname "$OUTPUT")" "$MSC_CACHE_DIR" /gpfs/scrubbed/jiawei/vision-transplant-caption/eval

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "checkpoint=$CHECKPOINT output=$OUTPUT max_samples=$MAX_SAMPLES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --standalone --nproc_per_node=4 devtools/generate_caption_prefix_snapshot.py \
  --checkpoint "$CHECKPOINT" \
  --training-config "$TRAIN_CONFIG" \
  --output "$OUTPUT" \
  --max-samples "$MAX_SAMPLES" \
  --max-new-tokens "$MAX_TOKENS" \
  --num-workers 4

echo "end=$(date --iso-8601=seconds)"
