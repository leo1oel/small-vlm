#!/bin/bash
#SBATCH --job-name=fact-attentive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=02:00:00
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${OUTPUT:?output directory required}"
: "${MODE:?extract or fit required}"
CHECKPOINT=${CHECKPOINT:-$VLM_RUNS_ROOT/caption-structure-20260905/source-separated/full/checkpoint-22667}
QUERY_CACHE=${QUERY_CACHE:-$VLM_RUNS_ROOT/fact-attentive-20260921}
python devtools/caption_fact_attentive.py "$MODE" \
    --checkpoint "$CHECKPOINT" --query-cache "$QUERY_CACHE" \
    --manifest "${MANIFEST:-artifacts/fact-path-manifest-20260921.json}" \
    --review "${REVIEW:-artifacts/fact-path-label-review-20260921.json}" \
    --shard "${SHARD:-0}" --output "$OUTPUT"
