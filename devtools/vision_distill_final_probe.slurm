#!/usr/bin/env bash
#SBATCH --job-name=vd-final-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/final-probe-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/final-probe-%j.log

set -euo pipefail

: "${RUN_DIR:?set RUN_DIR to the completed Stage-1 run}"
: "${PROBE:?set PROBE to imagenet or ade20k}"

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
STEP="${STEP:-12520}"
CHECKPOINT="$RUN_DIR/checkpoint-$STEP"

for artifact in model.safetensors trainer_state.json optimizer.pt; do
  if [[ ! -s "$CHECKPOINT/$artifact" ]]; then
    echo "incomplete checkpoint: $CHECKPOINT/$artifact" >&2
    exit 1
  fi
done
if [[ ! -s "$CHECKPOINT/vision_distill_config.json" && ! -s "$CHECKPOINT/config.json" ]]; then
  echo "checkpoint has neither vision_distill_config.json nor config.json: $CHECKPOINT" >&2
  exit 1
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
export WANDB_DIR="$ROOT/wandb"

case "$PROBE" in
  imagenet)
    REPRESENTATIONS="${REPRESENTATIONS:-teacher_dense student_projected native_hidden}"
    read -r -a representation_args <<<"$REPRESENTATIONS"
    OUT_DIR="${OUT_DIR:-$RUN_DIR/eval/imagenet-attentive-probe}"
    RESULT="$OUT_DIR/results.json"
    [[ -s "$RESULT" ]] && { echo "existing result: $RESULT"; exit 0; }
    mkdir -p "$OUT_DIR"
    torchrun --standalone --nproc_per_node=4 \
      devtools/imagenet_vision_distill_probe.py "$RUN_DIR" \
      --step "$STEP" \
      --imagenet-root /gpfs/datasets/imagenet \
      --output-dir "$OUT_DIR" \
      --representations "${representation_args[@]}" \
      --epochs 1 \
      --batch-size 128 \
      --val-batch-size 128 \
      --gradient-accumulation-steps 8 \
      --lr 1e-3 \
      --weight-decay 0.01 \
      --workers 8 \
      --seed 0 \
      --wandb-project small-vlm
    ;;
  ade20k)
    OUT_DIR="${OUT_DIR:-$RUN_DIR/eval/ade20k-native-probe}"
    RESULT="$OUT_DIR/results.json"
    [[ -s "$RESULT" ]] && { echo "existing result: $RESULT"; exit 0; }
    mkdir -p "$OUT_DIR"
    torchrun --standalone --nproc_per_node=4 \
      devtools/ade20k_vision_distill_probe.py "$RUN_DIR" \
      --step "$STEP" \
      --dataset-root /gpfs/scrubbed/jiawei/datasets/ADE20K/ADEChallengeData2016 \
      --representation native_hidden \
      --optimizer-steps 1250 \
      --batch-size 32 \
      --gradient-accumulation-steps 4 \
      --workers 8 \
      --lr 1e-3 \
      --weight-decay 0 \
      --warmup-steps 50 \
      --output-dir "$OUT_DIR" \
      --wandb-project small-vlm \
      --wandb-group "${WANDB_GROUP:-vd-final-probes}" \
      --wandb-name "${WANDB_NAME:-$(basename "$RUN_DIR")/ade20k-native}"
    ;;
  *)
    echo "unsupported PROBE=$PROBE" >&2
    exit 2
    ;;
esac

echo "[$PROBE] result=$RESULT"
