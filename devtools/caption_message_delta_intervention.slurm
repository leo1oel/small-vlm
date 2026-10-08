#!/usr/bin/env bash
#SBATCH --job-name=caption-msg-delta
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-msg-delta-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-msg-delta-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
TEACHER_CHECKPOINT=${TEACHER_CHECKPOINT:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}
STUDENT_CHECKPOINT=${STUDENT_CHECKPOINT:-$ROOT/caption-arm-c-read-token-r64-snapshot-dagger-round2-75/checkpoint-75}
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/r2-message-delta-intervention/results.json}
MAX_SAMPLES=${MAX_SAMPLES:-12}
MAX_TARGET_TOKENS=${MAX_TARGET_TOKENS:-64}
DELTA_SCALE=${DELTA_SCALE:-1.0}
PRESERVE_STUDENT_DELTA_NORM=${PRESERVE_STUDENT_DELTA_NORM:-0}
PRESERVE_STUDENT_MESSAGE_GEOMETRY=${PRESERVE_STUDENT_MESSAGE_GEOMETRY:-0}
NATIVE_PROMPT=${NATIVE_PROMPT:-0}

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

EXTRA_ARGS=()
if [[ "$PRESERVE_STUDENT_DELTA_NORM" == "1" ]]; then
  EXTRA_ARGS+=(--preserve-student-delta-norm)
fi
if [[ "$PRESERVE_STUDENT_MESSAGE_GEOMETRY" == "1" ]]; then
  EXTRA_ARGS+=(--preserve-student-message-geometry)
fi
if [[ "$NATIVE_PROMPT" == "1" ]]; then
  EXTRA_ARGS+=(--native-prompt)
fi

mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
python -u devtools/caption_message_delta_intervention.py \
  --teacher-checkpoint "$TEACHER_CHECKPOINT" \
  --student-checkpoint "$STUDENT_CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output "$OUTPUT" \
  --max-samples "$MAX_SAMPLES" \
  --max-target-tokens "$MAX_TARGET_TOKENS" \
  --delta-scale "$DELTA_SCALE" \
  "${EXTRA_ARGS[@]}"
echo "end=$(date --iso-8601=seconds)"
