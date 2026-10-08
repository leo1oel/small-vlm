#!/usr/bin/env bash
#SBATCH --job-name=transplant-sft
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-smoke/run/train-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-smoke/run/train-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
RUN_DIR=/gpfs/scrubbed/jiawei/vision-transplant-smoke/run/sft-smoke-500
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=huggingface
export WANDB_RUN_GROUP=vision-distill-transplant-functionality
export WANDB_NAME=vision-distill-transplant-imagenet10-sft-500step
export GRAD_PROBE=1
export GRAD_PROBE_EVERY=10

mkdir -p "$RUN_DIR"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u -m vlm -cn sft-transplant-smoke
echo "end=$(date --iso-8601=seconds)"
