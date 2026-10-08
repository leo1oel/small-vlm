#!/usr/bin/env bash
#SBATCH --job-name=caption-visual-evidence
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
TEACHER_CHECKPOINT="${VISUAL_EVIDENCE_TEACHER_CHECKPOINT:?set teacher checkpoint}"
STUDENT_CHECKPOINT="${VISUAL_EVIDENCE_STUDENT_CHECKPOINT:?set student checkpoint}"
EVAL_SET="${VISUAL_EVIDENCE_EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}"
OUTPUT="${VISUAL_EVIDENCE_OUTPUT:?set output path}"

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env
set +a

export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
mkdir -p "$(dirname "$OUTPUT")" "$MSC_CACHE_DIR"

python -u devtools/caption_visual_evidence_diagnostic.py \
  --teacher-checkpoint "$TEACHER_CHECKPOINT" \
  --student-checkpoint "$STUDENT_CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output "$OUTPUT" \
  --max-samples "${VISUAL_EVIDENCE_MAX_SAMPLES:-12}" \
  --max-target-tokens "${VISUAL_EVIDENCE_MAX_TARGET_TOKENS:-64}" \
  --max-sensitive-queries "${VISUAL_EVIDENCE_MAX_SENSITIVE_QUERIES:-16}"
