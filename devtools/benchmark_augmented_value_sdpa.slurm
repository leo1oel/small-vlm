#!/usr/bin/env bash
#SBATCH --job-name=augmented-v-sdpa
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/augmented-v-sdpa-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831/logs/augmented-v-sdpa-%j.log

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-single-pass-output-readers-20260831
mkdir -p "$ROOT/logs"
cd "$REPO"
vlm_load_modules
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
python -u devtools/benchmark_augmented_value_sdpa.py \
  --output "$ROOT/augmented-value-sdpa-kernel-benchmark.json"
