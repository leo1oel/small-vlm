#!/usr/bin/env bash
#SBATCH --job-name=imagenet-attn-bridge
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=04:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/imagenet-attn-bridge-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/imagenet-attn-bridge-%A-%a.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CHECKPOINTS=(
  "$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667"
  "$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667"
)
OUTPUTS=(
  "$ROOT/attention-bridge-analysis/imagenet-probe-continued"
  "$ROOT/attention-bridge-analysis/imagenet-probe-standalone"
)
checkpoint=${CHECKPOINTS[$SLURM_ARRAY_TASK_ID]}
output=${OUTPUTS[$SLURM_ARRAY_TASK_ID]}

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

mkdir -p "$output"
echo "node=$(hostname) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
torchrun --standalone --nproc_per_node=4 \
  devtools/imagenet_attention_bridge_probe.py "$checkpoint" \
  --output-dir "$output" \
  --imagenet-root /gpfs/datasets/imagenet \
  --epochs 1 \
  --batch-size 64 \
  --val-batch-size 64 \
  --gradient-accumulation-steps 8 \
  --lr 1e-3 \
  --weight-decay 0.01 \
  --workers 8 \
  --seed 0
echo "end=$(date --iso-8601=seconds)"
