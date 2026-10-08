#!/usr/bin/env bash
#SBATCH --job-name=fsal-layer-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%1
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/layer-probe-%A-%a.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/layer-probe-%A-%a.log

set -euo pipefail
REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825
MODE=${FULLY_SHARED_PROBE_MODE:?set FULLY_SHARED_PROBE_MODE to stage1 or caption}
EPOCH_LENGTH=${FULLY_SHARED_PROBE_EPOCH_LENGTH:-100}
OUTPUT_ROOT=${FULLY_SHARED_PROBE_OUTPUT_ROOT:-$ROOT/eval}
if [[ "$MODE" == stage1 ]]; then
  RUN=${FULLY_SHARED_PROBE_RUN:-$ROOT/stage1-pilot}
  STEPS=(100 500 1252)
  FLAG=--all-native-layers
elif [[ "$MODE" == caption ]]; then
  RUN=${FULLY_SHARED_PROBE_RUN:-$ROOT/caption-pilot}
  STEPS=(100 500 1000)
  FLAG=--all-lm-image-layers
else
  echo "FULLY_SHARED_PROBE_MODE must be stage1 or caption" >&2
  exit 2
fi
STEP=${FULLY_SHARED_PROBE_STEP:-${STEPS[$SLURM_ARRAY_TASK_ID]}}
OUTPUT="$OUTPUT_ROOT/$MODE-step-$STEP/layerwise-probe-epoch-length-$EPOCH_LENGTH"

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUTPUT"

torchrun --standalone --nproc_per_node=4 \
  devtools/imagenet_vision_distill_probe.py "$RUN" \
  --step "$STEP" \
  --imagenet-root /gpfs/datasets/imagenet \
  --output-dir "$OUTPUT" \
  "$FLAG" \
  --epochs 1 \
  --epoch-length "$EPOCH_LENGTH" \
  --batch-size 128 \
  --val-batch-size 128 \
  --gradient-accumulation-steps 4 \
  --lr 1e-3 \
  --weight-decay 0.01 \
  --workers 8 \
  --seed 0
