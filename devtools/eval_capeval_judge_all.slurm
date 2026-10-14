#!/usr/bin/env bash
#SBATCH --job-name=capeval-judge-all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
# Judges every captions file under $CAPEVAL_ROOT/captions/<model>.json in parallel (MODELS
# names them; the default is the 2026-09 encoder comparison). It only calls the Azure
# OpenAI API, so submit it with the profile's API shape and 8 CPUs:
#   devtools/submit.sh api --cpus-per-task=8 --mem=32G devtools/eval_capeval_judge_all.slurm

set -uo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
BENCHMARK_ROOT=$VLM_BENCHMARKS/CAPEval
ROOT=${CAPEVAL_ROOT:-$VLM_RUNS_ROOT/capeval}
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
