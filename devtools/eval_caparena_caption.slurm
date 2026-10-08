#!/usr/bin/env bash
#SBATCH --job-name=caparena-caption
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caparena/logs/caption-%x-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caparena/logs/caption-%x-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
BENCHMARK_ROOT=/gpfs/scrubbed/jiawei/benchmarks/CapArena
CHECKPOINT=${CHECKPOINT:?set CHECKPOINT}
OUTPUT=${OUTPUT:?set OUTPUT}
LIMIT=${LIMIT:-0}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env
set +a

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
mkdir -p "$(dirname "$OUTPUT")" /gpfs/scrubbed/jiawei/vision-distill-stage1/caparena/logs

echo "node=$(hostname) job=${SLURM_JOB_ID} checkpoint=$CHECKPOINT start=$(date --iso-8601=seconds)"
python -u devtools/eval_caparena_caption.py \
  --checkpoint "$CHECKPOINT" \
  --images-dir "$BENCHMARK_ROOT/caparena_auto_docci_600" \
  --benchmark-json "$BENCHMARK_ROOT/data/caparena_auto/caparena_auto_600.json" \
  --output "$OUTPUT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --limit "$LIMIT"
echo "end=$(date --iso-8601=seconds)"
