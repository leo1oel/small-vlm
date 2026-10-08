#!/usr/bin/env bash
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=02:00:00
set -euo pipefail
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$PWD/src:$PWD/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec .venv/bin/python devtools/caption_same_fact_diagnostic.py \
  --checkpoint "${CHECKPOINT:?}" --label "${LABEL:?}" \
  --manifest "${MANIFEST:?}" --output "${OUTPUT:?}" \
  --num-shards "${NUM_SHARDS:-1}" --shard-index "${SHARD_INDEX:-0}"
