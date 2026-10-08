#!/usr/bin/env bash
#SBATCH --job-name=transplant-eval
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-smoke/run/eval-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-smoke/run/eval-%A-%a.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
RUN_DIR=/gpfs/scrubbed/jiawei/vision-transplant-smoke/run/sft-smoke-500
STEPS=(0 500)
STEP=${STEPS[$SLURM_ARRAY_TASK_ID]}
CHECKPOINT="$RUN_DIR/checkpoint-$STEP"
OUTPUT=/gpfs/scrubbed/jiawei/vision-transplant-smoke/run/eval/checkpoint-$STEP

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -u devtools/eval_transplant_smoke.py "$CHECKPOINT" \
  --output-dir "$OUTPUT" \
  --batch-size 16 \
  --wandb-project huggingface \
  --wandb-group vision-distill-transplant-functionality \
  --wandb-name "vision-distill-transplant-eval-step-$STEP"
