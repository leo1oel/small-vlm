#!/usr/bin/env bash
#SBATCH --job-name=native-aim-full
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=24:00:00
#SBATCH --array=0-9%3
#SBATCH --output=/gpfs/scrubbed/jiawei/encoder-free-study/attentive-imagenet/logs/full-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/encoder-free-study/attentive-imagenet/logs/full-%A-%a.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
STUDY=/gpfs/scrubbed/jiawei/encoder-free-study
ROOT=$STUDY/attentive-imagenet
TAGS=(neo10_2 neo10_9 neo15_2 neo15_9 sail gemma12 mono eve2 fuyu eve1)
BATCHES=(16 16 16 16 16 16 8 8 16 8)
ACCUM=(32 32 32 32 32 32 64 64 32 64)
tag=${TAGS[$SLURM_ARRAY_TASK_ID]}
batch=${BATCHES[$SLURM_ARRAY_TASK_ID]}
accum=${ACCUM[$SLURM_ARRAY_TASK_ID]}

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
mkdir -p "$ROOT/logs" "$ROOT/full/$tag"
if [[ -s "$ROOT/full/$tag/results.json" ]]; then
  echo "existing result: $ROOT/full/$tag/results.json"
  exit 0
fi
echo "host=$(hostname) tag=$tag batch=$batch accum=$accum job=$SLURM_JOB_ID start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
torchrun --standalone --nproc_per_node=8 \
  devtools/imagenet_native_attentive_probe.py "$tag" \
  --output-dir "$ROOT/full/$tag" \
  --imagenet-root /gpfs/datasets/imagenet \
  --layout-cache "$ROOT/imagenet-layout.pt" \
  --epochs 1 \
  --batch-size "$batch" \
  --val-batch-size "$batch" \
  --gradient-accumulation-steps "$accum" \
  --lr 1e-3 \
  --weight-decay 0.01 \
  --workers 2 \
  --seed 0 \
  --log-every 1000
echo "end=$(date --iso-8601=seconds)"
