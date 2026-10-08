#!/usr/bin/env bash
#SBATCH --job-name=caption-layer-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-layer-probe-%A-%a.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-layer-probe-%A-%a.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN_DIRS=(
  "$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m"
  "$ROOT/caption-siglip2-naflex-arm-c-1m-ropefix"
)
OUTPUT_DIRS=(
  "$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/eval/final-vision/imagenet-layerwise-attentive-native-hidden"
  "$ROOT/caption-siglip2-naflex-arm-c-1m-ropefix/eval/final-vision/imagenet-layerwise-attentive"
)

run_dir=${RUN_DIRS[$SLURM_ARRAY_TASK_ID]}
output_dir=${OUTPUT_DIRS[$SLURM_ARRAY_TASK_ID]}
result=$output_dir/results.json

if [[ -s "$result" ]]; then
  echo "existing result: $result"
  exit 0
fi

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$output_dir"
torchrun --standalone --nproc_per_node=4 \
  devtools/imagenet_vision_distill_probe.py "$run_dir" \
  --step 22667 \
  --imagenet-root /gpfs/datasets/imagenet \
  --output-dir "$output_dir" \
  --all-native-layers \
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

echo "result=$result"
