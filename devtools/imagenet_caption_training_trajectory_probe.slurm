#!/usr/bin/env bash
#SBATCH --job-name=caption-step-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --array=0-20%4
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-step-probe-%A-%a.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-step-probe-%A-%a.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN_DIRS=(
  "$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m"
  "$ROOT/caption-siglip2-naflex-arm-c-1m-ropefix"
  "$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill"
)
ARM_NAMES=(external_ce native_ce native_distill_ce)
STEPS=(1000 3000 5000 10000 15000 20000 22667)

steps_per_arm=${#STEPS[@]}
arm_index=$((SLURM_ARRAY_TASK_ID / steps_per_arm))
step_index=$((SLURM_ARRAY_TASK_ID % steps_per_arm))
run_dir=${RUN_DIRS[$arm_index]}
arm=${ARM_NAMES[$arm_index]}
step=${STEPS[$step_index]}
output_dir="$run_dir/eval/training-trajectory/step-$step/imagenet-lm-image-rows"
result="$output_dir/results.json"

if [[ -s "$result" ]]; then
  echo "existing result: $result"
  exit 0
fi
if [[ ! -s "$run_dir/checkpoint-$step/model.safetensors" ]]; then
  echo "missing checkpoint: $run_dir/checkpoint-$step/model.safetensors" >&2
  exit 1
fi

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$output_dir"
echo "arm=$arm step=$step host=$(hostname) job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID start=$(date --iso-8601=seconds)"
torchrun --standalone --nproc_per_node=4 \
  devtools/imagenet_vision_distill_probe.py "$run_dir" \
  --step "$step" \
  --imagenet-root /gpfs/datasets/imagenet \
  --output-dir "$output_dir" \
  --all-lm-image-layers \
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
echo "result=$result end=$(date --iso-8601=seconds)"
