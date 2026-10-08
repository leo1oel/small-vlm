#!/usr/bin/env bash
#SBATCH --job-name=native-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=02:30:00
#SBATCH --array=0-7%8
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/native-probe-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/native-probe-%A-%a.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
ARMS=(
  imagenet-20ep
  imagenet-random-20ep
  imagenet-random-ffn-20ep
  imagenet-random-mse-20ep
)
STEPS=(625 1250 1875 2500 3125 3750 4375 5000 5625 6250 6875 7500 8125 8750 9375 10000 10625 11250 11875 12500)

arm_index=$((SLURM_ARRAY_TASK_ID / 2))
half=$((SLURM_ARRAY_TASK_ID % 2))
arm=${ARMS[$arm_index]}
run_dir="${ROOT}/runs/native-qwen3-clip-distill-${arm}"
output_root="${ROOT}/imagenet-attentive-${arm}"

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$REPO/src"

for ((index = half * 10; index < half * 10 + 10; index++)); do
  step=${STEPS[$index]}
  output_dir="${output_root}/step-${step}"
  result="${output_dir}/native_hidden_results.json"
  if [[ -s "$result" ]]; then
    echo "Skipping existing $result"
    continue
  fi
  torchrun --standalone --nproc_per_node=2 \
    devtools/imagenet_vision_distill_probe.py "$run_dir" \
    --step "$step" \
    --imagenet-root /gpfs/datasets/imagenet \
    --output-dir "$output_dir" \
    --representations native_hidden \
    --results-name native_hidden_results.json \
    --state-name native_hidden_probe_state.pt \
    --epochs 1 \
    --batch-size 2048 \
    --val-batch-size 2048 \
    --lr 1e-3 \
    --weight-decay 0.01 \
    --workers 8 \
    --seed 0
done
