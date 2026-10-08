#!/usr/bin/env bash
#SBATCH --job-name=caption-manifold-trajectory
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=220G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-interface-analysis/checkpoint-manifold-trajectory-20260827/logs/run-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-interface-analysis/checkpoint-manifold-trajectory-20260827/logs/run-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
OUTPUT=${MANIFOLD_OUTPUT:-$ROOT/caption-interface-analysis/checkpoint-manifold-trajectory-20260827}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled

mkdir -p "$OUTPUT" "$OUTPUT/logs"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u devtools/caption_checkpoint_manifold_trajectory.py \
  --output-dir "$OUTPUT" \
  "$@"

echo "end=$(date --iso-8601=seconds)"
