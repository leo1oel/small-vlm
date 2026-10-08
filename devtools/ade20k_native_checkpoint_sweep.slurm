#!/usr/bin/env bash
# One allocation evaluates all four distillation arms at one checkpoint. Each
# H200 owns an independent probe, avoiding four-GPU DDP scheduling overhead.
#SBATCH --job-name=ade-native-sweep
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=01:00:00
#SBATCH --array=0-19%4
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/ade-native-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/ade-native-%A-%a.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
DATA=/gpfs/scrubbed/jiawei/datasets/ADE20K/ADEChallengeData2016
ARMS=(
  imagenet-20ep
  imagenet-random-20ep
  imagenet-random-ffn-20ep
  imagenet-random-mse-20ep
)
STEPS=(625 1250 1875 2500 3125 3750 4375 5000 5625 6250 6875 7500 8125 8750 9375 10000 10625 11250 11875 12500)

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$REPO/src"

step=${STEPS[$SLURM_ARRAY_TASK_ID]}
pids=()
for gpu in 0 1 2 3; do
  arm=${ARMS[$gpu]}
  run_dir="${ROOT}/runs/native-qwen3-clip-distill-${arm}"
  output_dir="${ROOT}/ade20k-native/${arm}/step-${step}"
  if [[ -s "${output_dir}/results.json" ]]; then
    echo "Skipping existing ${output_dir}/results.json"
    continue
  fi
  mkdir -p "$output_dir"
  CUDA_VISIBLE_DEVICES=$gpu python devtools/ade20k_vision_distill_probe.py "$run_dir" \
    --step "$step" \
    --dataset-root "$DATA" \
    --representation native_hidden \
    --optimizer-steps 1250 \
    --batch-size 128 \
    --gradient-accumulation-steps 4 \
    --workers 8 \
    --lr 1e-3 \
    --weight-decay 0 \
    --warmup-steps 50 \
    --output-dir "$output_dir" \
    >"${output_dir}/probe.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
