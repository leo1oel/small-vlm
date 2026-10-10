#!/usr/bin/env bash
#SBATCH --job-name=e1234-eval
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/e1234-eval-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/e1234-eval-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/e1234-completion-20260923
CASE=${CASE:?set CASE}
STEP=${STEP:?set STEP}
MODE=${MODE:?set MODE=generation, judge, or fixed12}
export CHECKPOINT="$ROOT/$CASE/checkpoint-$STEP"
export OUTPUT="$ROOT/$CASE/eval/$STEP/captions.jsonl"
export CAPTIONS="$OUTPUT" MODEL_NAME="$CASE-$STEP"
export OUTPUT_DIR="$ROOT/$CASE/eval/$STEP/capeval"
export WANDB_MODE=offline
cd "$REPO"
case "$MODE" in
  generation) exec bash devtools/eval_capeval_caption.slurm ;;
  judge) export CAPARENA_JUDGE_MODEL=gpt-5.4-2026-03-05; exec bash devtools/eval_capeval_judge.slurm ;;
  fixed12)
    type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
    module load gcc/13.4.0 cuda/13.0.0
    export PYTHONPATH="$REPO/src:$REPO/devtools"
    export HF_HOME=/gpfs/scrubbed/jiawei/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    exec .venv/bin/python devtools/eval_recap_caption.py "$CHECKPOINT" \
      --eval-set-dir /gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set \
      --output-dir "$ROOT/$CASE/eval/$STEP/fixed12" --max-new-tokens 96
    ;;
  *) echo "unknown MODE=$MODE" >&2; exit 2 ;;
esac
