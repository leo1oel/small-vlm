#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-shared-text-o/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-shared-text-o/logs/%x-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-shared-text-o
ARM=${1:?usage: sbatch $0 plain|reader}
case "$ARM" in
  plain)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-shared-text-o-caption-plain-full
    OUTPUT="$ROOT/plain-full"
    ;;
  reader)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-shared-text-o-normalized-reader-caption-full
    OUTPUT="$ROOT/normalized-reader-full"
    ;;
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac

mkdir -p "$ROOT/logs" "$ROOT/wandb" "$OUTPUT"
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1
export VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=native-arm-e-shared-text-o-caption
export WANDB_JOB_TYPE=full-training
export WANDB_NAME="native-arm-e-shared-text-o-$ARM-full"
export WANDB_RUN_ID="s2sharedowritecompatible${ARM}20260904"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"

requeue_before_timeout() {
  echo "[shared-text-o-caption] requeue=$(date -Is) job=$SLURM_JOB_ID arm=$ARM"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue_before_timeout USR1

echo "[shared-text-o-caption] arm=$ARM start=$(date -Is) output=$OUTPUT"
echo "source=write-compatible-shared-text-o-stage1 checkpoint-12520"
echo "objective=caption CE + existing final-layer Stage-1 retention; steps=22667"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  hydra.run.dir="$OUTPUT/hydra"
echo "[shared-text-o-caption] end=$(date -Is) arm=$ARM"
