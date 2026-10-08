#!/usr/bin/env bash
#SBATCH --job-name=encoder-aim-smoke
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/gpfs/scrubbed/jiawei/encoder-free-study/attentive-imagenet/logs/encoder-smoke-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/encoder-free-study/attentive-imagenet/logs/encoder-smoke-%A-%a.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
STUDY=/gpfs/scrubbed/jiawei/encoder-free-study
ROOT=$STUDY/attentive-imagenet
TAGS=(llava15_7 qwen25vl_7)
CACHES=(hf hf-v2)
tag=${TAGS[$SLURM_ARRAY_TASK_ID]}
cache=${CACHES[$SLURM_ARRAY_TASK_ID]}
batch=${BATCH_OVERRIDE:-16}

type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source "$STUDY/env/bin/activate"
export HF_HOME="$STUDY/$cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$STUDY/cache/triton"
export XDG_CACHE_HOME="$STUDY/cache/xdg"

cd "$REPO"
output="$ROOT/encoder-smoke/$tag"
rm -rf "$output"
mkdir -p "$ROOT/logs" "$output"
echo "host=$(hostname) tag=$tag batch=$batch job=$SLURM_JOB_ID start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
torchrun --standalone --nproc_per_node=1 \
  devtools/imagenet_native_attentive_probe.py "$tag" \
  --output-dir "$output" \
  --imagenet-root /gpfs/datasets/imagenet \
  --layout-cache "$ROOT/imagenet-layout.pt" \
  --epochs 1 \
  --batch-size "$batch" \
  --val-batch-size "$batch" \
  --gradient-accumulation-steps 1 \
  --train-batches 2 \
  --val-batches 2 \
  --lr 1e-3 \
  --weight-decay 0.01 \
  --workers 2 \
  --seed 0 \
  --log-every 1
echo "end=$(date --iso-8601=seconds)"
