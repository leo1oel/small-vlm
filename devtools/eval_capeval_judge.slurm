#!/usr/bin/env bash
#SBATCH --job-name=capeval-judge
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/capeval/logs/judge-%x-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/capeval/logs/judge-%x-%j.out

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
BENCHMARK_ROOT=$VLM_BENCHMARKS/CAPEval
CAPTIONS=${CAPTIONS:?set CAPTIONS}
MODEL_NAME=${MODEL_NAME:?set MODEL_NAME}
OUTPUT_DIR=${OUTPUT_DIR:?set OUTPUT_DIR}
WORKERS=${WORKERS:-8}

cd "$REPO"
source .venv/bin/activate
vlm_load_secrets AZURE_OPENAI_ENDPOINT AZURE_OPENAI_API_KEY AZURE_OPENAI_DEPLOYMENT AZURE_OPENAI_API_VERSION
JUDGE_MODEL=${CAPARENA_JUDGE_MODEL:-}
mkdir -p "$OUTPUT_DIR" "$VLM_RUNS_ROOT/capeval/logs"

echo "node=$(hostname) job=${SLURM_JOB_ID} model=$MODEL_NAME start=$(date --iso-8601=seconds)"
JUDGE_ARGS=()
if [[ -n "$JUDGE_MODEL" ]]; then
  JUDGE_ARGS+=(--judge-model "$JUDGE_MODEL")
fi
python -u devtools/eval_capeval_judge.py \
  --benchmark-root "$BENCHMARK_ROOT" \
  --captions "$CAPTIONS" \
  --model-name "$MODEL_NAME" \
  --output-dir "$OUTPUT_DIR" \
  --workers "$WORKERS" \
  "${JUDGE_ARGS[@]}"
echo "end=$(date --iso-8601=seconds)"
