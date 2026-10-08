#!/bin/bash
#SBATCH --job-name=fact-attentive
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=02:00:00
set -euo pipefail
source /etc/profile.d/lmod.sh
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$PWD/src:$PWD/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${OUTPUT:?output directory required}"
: "${MODE:?extract or fit required}"
CHECKPOINT=${CHECKPOINT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-structure-20260905/source-separated/full/checkpoint-22667}
QUERY_CACHE=${QUERY_CACHE:-/gpfs/scrubbed/jiawei/vision-distill-stage1/fact-attentive-20260921}
.venv/bin/python devtools/caption_fact_attentive.py "$MODE" \
    --checkpoint "$CHECKPOINT" --query-cache "$QUERY_CACHE" \
    --manifest "${MANIFEST:-artifacts/fact-path-manifest-20260921.json}" \
    --review "${REVIEW:-artifacts/fact-path-label-review-20260921.json}" \
    --shard "${SHARD:-0}" --output "$OUTPUT"
