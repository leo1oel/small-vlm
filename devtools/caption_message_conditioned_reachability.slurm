#!/usr/bin/env bash
#SBATCH --job-name=caption-msg-conditioned
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-msg-conditioned-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-msg-conditioned-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
TEACHER_CHECKPOINT=${TEACHER_CHECKPOINT:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}
STUDENT_CHECKPOINT=${STUDENT_CHECKPOINT:-$ROOT/caption-arm-c-centered-interface-ce-coexist-w1-100/checkpoint-100}
EVAL_SET=${EVAL_SET:-$ROOT/caption-interface-analysis/training-subspace-set-64}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/conditioned-message-reachability-64/results.json}
ACTIVATION_CACHE=${ACTIVATION_CACHE:-$ROOT/caption-interface-analysis/conditioned-message-reachability-64/activations.pt}
ARCHITECTURE=${ARCHITECTURE:-post_mix}
RANKS=${RANKS:-8 32}
STEPS=${STEPS:-1000}
BATCH_IMAGES=${BATCH_IMAGES:-16}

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

mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
python -u devtools/caption_message_conditioned_reachability.py \
  --teacher-checkpoint "$TEACHER_CHECKPOINT" \
  --student-checkpoint "$STUDENT_CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output "$OUTPUT" \
  --activation-cache "$ACTIVATION_CACHE" \
  --max-samples 64 \
  --fit-samples 48 \
  --max-prefix-tokens 8 \
  --target-scale 0.25 \
  --architecture "$ARCHITECTURE" \
  --ranks $RANKS \
  --steps "$STEPS" \
  --batch-images "$BATCH_IMAGES" \
  --learning-rate 0.001 \
  --null-weight 10
echo "end=$(date --iso-8601=seconds)"
