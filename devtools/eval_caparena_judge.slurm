#!/usr/bin/env bash
#SBATCH --job-name=caparena-judge
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caparena/logs/judge-%x-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caparena/logs/judge-%x-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
BENCHMARK_ROOT=/gpfs/scrubbed/jiawei/benchmarks/CapArena
CAPTIONS=${CAPTIONS:?set CAPTIONS}
MODEL_NAME=${MODEL_NAME:?set MODEL_NAME}
OUTPUT=${OUTPUT:?set OUTPUT}
JUDGE_PROVIDER=${CAPARENA_JUDGE_PROVIDER:-auto}
JUDGE_MODEL=${CAPARENA_JUDGE_MODEL:-}

cd "$REPO"
source .venv/bin/activate
set -a
source .env
set +a
export PYTHONPATH="$REPO/src"
mkdir -p "$(dirname "$OUTPUT")" /gpfs/scrubbed/jiawei/vision-distill-stage1/caparena/logs

echo "node=$(hostname) job=${SLURM_JOB_ID} model=$MODEL_NAME start=$(date --iso-8601=seconds)"
JUDGE_ARGS=(--judge-provider "$JUDGE_PROVIDER")
if [[ -n "$JUDGE_MODEL" ]]; then
  JUDGE_ARGS+=(--judge-model "$JUDGE_MODEL")
fi
python -u devtools/eval_caparena_judge.py \
  --benchmark-root "$BENCHMARK_ROOT" \
  --captions "$CAPTIONS" \
  --model-name "$MODEL_NAME" \
  --output "$OUTPUT" \
  "${JUDGE_ARGS[@]}"
echo "end=$(date --iso-8601=seconds)"
