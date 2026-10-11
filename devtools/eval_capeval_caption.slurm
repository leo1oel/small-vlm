#!/usr/bin/env bash
#SBATCH --job-name=capeval-caption
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/capeval/logs/caption-%x-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/capeval/logs/caption-%x-%j.out

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
BENCHMARK_ROOT=/gpfs/scrubbed/jiawei/benchmarks/CAPEval
CHECKPOINT=${CHECKPOINT:?set CHECKPOINT}
OUTPUT=${OUTPUT:?set OUTPUT}
LIMIT=${LIMIT:-0}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}

cd "$REPO"
vlm_load_modules
source .venv/bin/activate

export PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
mkdir -p "$(dirname "$OUTPUT")" /gpfs/scrubbed/jiawei/vision-distill-stage1/capeval/logs

echo "node=$(hostname) job=${SLURM_JOB_ID} checkpoint=$CHECKPOINT start=$(date --iso-8601=seconds)"
python -u devtools/eval_capeval_caption.py \
  --checkpoint "$CHECKPOINT" \
  --images-dir "$BENCHMARK_ROOT/data/image" \
  --checklist-jsonl "$BENCHMARK_ROOT/data/checklist.jsonl" \
  --output "$OUTPUT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --limit "$LIMIT"
echo "end=$(date --iso-8601=seconds)"
