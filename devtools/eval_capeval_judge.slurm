#!/usr/bin/env bash
#SBATCH --job-name=capeval-judge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
# CAPEval judging of one captions file through the Azure OpenAI deployment in the runner
# secrets. It only calls the API, so it asks for no GPU; submit it with the profile's
# API shape (on a cluster whose partitions all require a GPU, that shape names the
# smallest one):
#   CAPTIONS=<eval dir>/capeval-captions.json MODEL_NAME=<id>-<arm> OUTPUT_DIR=<eval dir>/judge \
#     devtools/submit.sh api devtools/eval_capeval_judge.slurm
# PASSES (default 3) independent judge passes go to OUTPUT_DIR/pass-<k>/, one after the
# other; a single pass moves C and P by 1-2 points, so eval_stats.py averages the passes
# and folds judge noise into its intervals. A rerun resumes every unfinished pass,
# judging only its missing images, and leaves finished passes untouched; each pass
# records failed images as public receipts in pass-<k>/judge_errors.json.
# LIMIT=<n> judges only the first n captions, for a smoke run.

set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
BENCHMARK_ROOT=$VLM_BENCHMARKS/CAPEval
CAPTIONS=${CAPTIONS:?set CAPTIONS}
MODEL_NAME=${MODEL_NAME:?set MODEL_NAME}
OUTPUT_DIR=${OUTPUT_DIR:?set OUTPUT_DIR}
WORKERS=${WORKERS:-8}
PASSES=${PASSES:-3}

cd "$REPO"
source "$VLM_VENV/bin/activate"
vlm_load_secrets AZURE_OPENAI_ENDPOINT AZURE_OPENAI_API_KEY AZURE_OPENAI_DEPLOYMENT AZURE_OPENAI_API_VERSION
JUDGE_MODEL=${CAPARENA_JUDGE_MODEL:-}
mkdir -p "$OUTPUT_DIR"

echo "node=$(hostname) job=${SLURM_JOB_ID} model=$MODEL_NAME start=$(date --iso-8601=seconds)"
JUDGE_ARGS=()
[[ -z "${LIMIT:-}" ]] || JUDGE_ARGS+=(--limit "$LIMIT")
if [[ -n "$JUDGE_MODEL" ]]; then
  JUDGE_ARGS+=(--judge-model "$JUDGE_MODEL")
fi
for pass in $(seq 1 "$PASSES"); do
  echo "pass $pass of $PASSES start=$(date --iso-8601=seconds)"
  python -u devtools/eval_capeval_judge.py \
    --benchmark-root "$BENCHMARK_ROOT" \
    --captions "$CAPTIONS" \
    --model-name "$MODEL_NAME" \
    --output-dir "$OUTPUT_DIR/pass-$pass" \
    --workers "$WORKERS" \
    "${JUDGE_ARGS[@]}"
done
echo "end=$(date --iso-8601=seconds)"
