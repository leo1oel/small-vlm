#!/usr/bin/env bash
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
export HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python devtools/caption_same_fact_diagnostic.py \
  --checkpoint "${CHECKPOINT:?}" --label "${LABEL:?}" \
  --manifest "${MANIFEST:?}" --output "${OUTPUT:?}" \
  --num-shards "${NUM_SHARDS:-1}" --shard-index "${SHARD_INDEX:-0}"
