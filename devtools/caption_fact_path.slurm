#!/bin/bash
#SBATCH --job-name=fact-path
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
: "${OUTPUT:?fresh output directory required}"
CHECKPOINT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-structure-20260905/source-separated/full/checkpoint-22667
.venv/bin/python devtools/caption_fact_path.py extract \
    --checkpoint "$CHECKPOINT" \
    --manifest artifacts/fact-path-manifest-20260921.json --output "$OUTPUT"
.venv/bin/python devtools/caption_fact_path.py probe --output "$OUTPUT"
