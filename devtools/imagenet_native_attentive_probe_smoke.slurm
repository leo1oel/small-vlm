#!/usr/bin/env bash
#SBATCH --job-name=native-aim-smoke
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --array=0-9%3
#SBATCH --output=/gpfs/scrubbed/jiawei/encoder-free-study/attentive-imagenet/logs/smoke-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/encoder-free-study/attentive-imagenet/logs/smoke-%A-%a.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
STUDY=/gpfs/scrubbed/jiawei/encoder-free-study
ROOT=$STUDY/attentive-imagenet
TAGS=(neo10_2 neo10_9 neo15_2 neo15_9 sail gemma12 mono eve2 fuyu eve1)
BATCHES=(4 2 4 2 4 1 2 1 1 1)
tag=${TAGS[$SLURM_ARRAY_TASK_ID]}
batch=${BATCH_OVERRIDE:-${BATCHES[$SLURM_ARRAY_TASK_ID]}}

type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
case "$tag" in
  neo10_2|mono)
    source "$STUDY/env-neo/bin/activate"
    export HF_HOME="$STUDY/hf"
    ;;
  neo10_9|sail)
    source "$STUDY/env-neo/bin/activate"
    export HF_HOME="$STUDY/hf-v2"
    ;;
  gemma12)
    source "$STUDY/env/bin/activate"
    export HF_HOME="$STUDY/hf-v2"
    ;;
  neo15_2|neo15_9|eve1|eve2)
    source "$STUDY/env-neo/bin/activate"
    export HF_HOME="$STUDY/hf-v3"
    ;;
  fuyu)
    source "$STUDY/env/bin/activate"
    export HF_HOME="$STUDY/hf-v3"
    ;;
esac
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$STUDY/cache/triton"
export XDG_CACHE_HOME="$STUDY/cache/xdg"

cd "$REPO"
mkdir -p "$ROOT/logs" "$ROOT/smoke/$tag"
echo "host=$(hostname) tag=$tag batch=$batch job=$SLURM_JOB_ID start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
gpu_count=$(nvidia-smi --list-gpus | wc -l)
torchrun --standalone --nproc_per_node="$gpu_count" \
  devtools/imagenet_native_attentive_probe.py "$tag" \
  --output-dir "$ROOT/smoke/$tag" \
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
