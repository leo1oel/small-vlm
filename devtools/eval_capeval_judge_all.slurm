#!/usr/bin/env bash
#SBATCH --job-name=capeval-judge-all
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/capeval/logs/judge-all-%j.out
# The judge only calls the Azure OpenAI API, so it asks for no GPU: on Tillicum a GPU-less
# job runs on the default partition and bills no GPU hours. On a cluster whose partitions
# require a GPU, add one on the sbatch line (Tillicum: -p gpu-h200-mig --gpus=1
# --cpus-per-task=2, a MIG slice, which takes at most 2 CPUs).
# Stdout and stderr share the --output log; pass --output on another cluster.

set -uo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
BENCHMARK_ROOT=$VLM_BENCHMARKS/CAPEval
ROOT=${CAPEVAL_ROOT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/capeval}
WORKERS=${WORKERS:-8}

cd "$REPO"
source "$VLM_VENV/bin/activate"
vlm_load_secrets AZURE_OPENAI_ENDPOINT AZURE_OPENAI_API_KEY AZURE_OPENAI_DEPLOYMENT AZURE_OPENAI_API_VERSION || exit 1
mkdir -p "$ROOT/judgments" "$ROOT/logs"

if [[ -n ${MODELS:-} ]]; then
  read -r -a models <<<"$MODELS"
else
  models=(
    siglip2-trainable-l1
    siglip2-frozen-l1
    siglip2-frozen-l16
    armc-trainable-l1
    armc-frozen-l1
    armc-frozen-l16
    native-armc-continued-distill
    native-dualffn-3data-ce
  )
fi

echo "node=$(hostname) job=${SLURM_JOB_ID} workers_per_model=$WORKERS start=$(date --iso-8601=seconds)"
pids=()
for model in "${models[@]}"; do
  python -u devtools/eval_capeval_judge.py \
    --benchmark-root "$BENCHMARK_ROOT" \
    --captions "$ROOT/captions/$model.json" \
    --model-name "$model" \
    --output-dir "$ROOT/judgments/$model" \
    --workers "$WORKERS" \
    >"$ROOT/logs/judge-$model-${SLURM_JOB_ID}.out" 2>&1 &
  pids+=("$!")
done

status=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    echo "judge failed: ${models[$index]} (see per-model log)" >&2
    status=1
  fi
done
echo "end=$(date --iso-8601=seconds) status=$status"
exit "$status"
