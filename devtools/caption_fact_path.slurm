#!/bin/bash
#SBATCH --job-name=fact-path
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
: "${OUTPUT:?fresh output directory required}"
CHECKPOINT=${CHECKPOINT:-$VLM_RUNS_ROOT/caption-structure-20260905/source-separated/full/checkpoint-22667}
python devtools/caption_fact_path.py extract \
    --checkpoint "$CHECKPOINT" \
    --manifest artifacts/fact-path-manifest-20260921.json --output "$OUTPUT"
python devtools/caption_fact_path.py probe --output "$OUTPUT"
