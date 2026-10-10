#!/usr/bin/env bash
#SBATCH --job-name=reader-layer-audit
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=04:00:00
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec .venv/bin/python -u devtools/caption_reader_layer_ablation.py "$@"
