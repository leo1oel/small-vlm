#!/usr/bin/env bash
#SBATCH --job-name=nonlinear-read-map
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CHECKPOINT=${CHECKPOINT:-$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667}
TRAIN_SET=${TRAIN_SET:-$ROOT/caption-interface-analysis/training-subspace-set-512-seed31}
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
ROUTE=${ROUTE:-kv}
BOTTLENECK=${BOTTLENECK:-64}
STEPS=${STEPS:-3000}
LR=${LR:-0.0003}
TRAIN_SAMPLES=${TRAIN_SAMPLES:-512}
EVAL_SAMPLES=${EVAL_SAMPLES:-12}
TRAIN_TARGET_TOKENS=${TRAIN_TARGET_TOKENS:-32}
EVAL_TARGET_TOKENS=${EVAL_TARGET_TOKENS:-64}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/trained-per-layer-nonlinear-read-r${BOTTLENECK}-${ROUTE}}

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
mkdir -p "$OUTPUT" /gpfs/scrubbed/jiawei/vision-transplant-caption/eval

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "route=$ROUTE bottleneck=$BOTTLENECK steps=$STEPS lr=$LR output=$OUTPUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u devtools/train_caption_nonlinear_read_transform.py \
  --checkpoint "$CHECKPOINT" \
  --train-set-dir "$TRAIN_SET" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT" \
  --route "$ROUTE" \
  --bottleneck-size "$BOTTLENECK" \
  --steps "$STEPS" \
  --learning-rate "$LR" \
  --train-samples "$TRAIN_SAMPLES" \
  --eval-samples "$EVAL_SAMPLES" \
  --train-target-tokens "$TRAIN_TARGET_TOKENS" \
  --eval-target-tokens "$EVAL_TARGET_TOKENS"

echo "end=$(date --iso-8601=seconds)"
