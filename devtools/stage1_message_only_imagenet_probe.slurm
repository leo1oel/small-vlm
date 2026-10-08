#!/usr/bin/env bash
#SBATCH --job-name=message-only-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/message-only-probe-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/message-only-probe-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN_DIR=$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-message-only
OUTPUT_DIR=$RUN_DIR/eval/imagenet-attentive-probe

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUTPUT_DIR"
torchrun --standalone --nproc_per_node=4 \
  devtools/imagenet_vision_distill_probe.py "$RUN_DIR" \
  --step 12520 \
  --imagenet-root /gpfs/datasets/imagenet \
  --output-dir "$OUTPUT_DIR" \
  --results-name results.json \
  --state-name attentive_state.pt \
  --epochs 1 \
  --batch-size 128 \
  --val-batch-size 128 \
  --gradient-accumulation-steps 8 \
  --lr 1e-3 \
  --weight-decay 0.01 \
  --workers 8 \
  --seed 0
