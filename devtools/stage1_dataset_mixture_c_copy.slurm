#!/usr/bin/env bash
#SBATCH --job-name=vlm-ccopy-mix
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/c-copy-dataset-mix-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/c-copy-dataset-mix-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CASE=${CASE:?submit with CASE=cc12m, imagenet-dcvlm, imagenet-cc12m, or imagenet-dcvlm-cc12m}

case "$CASE" in
  cc12m)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-cc12m-s1
    RUN="$ROOT/campaign-siglip2-naflex-cc12m-arm-c-copy-final-only-12520"
    WANDB_ID=s2cc12mccopyfinal1252020260817
    ;;
  imagenet-dcvlm)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-imagenet-dcvlm-s1
    RUN="$ROOT/campaign-siglip2-naflex-imagenet-dcvlm-arm-c-copy-final-only-12520"
    WANDB_ID=s2imdcvlmccopyfinal1252020260817
    ;;
  imagenet-cc12m)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-imagenet-cc12m-s1
    RUN="$ROOT/campaign-siglip2-naflex-imagenet-cc12m-arm-c-copy-final-only-12520"
    WANDB_ID=s2imcc12mccopyfinal1252020260817
    ;;
  imagenet-dcvlm-cc12m)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-imagenet-dcvlm-cc12m-s1
    RUN="$ROOT/campaign-siglip2-naflex-imagenet-dcvlm-cc12m-arm-c-copy-final-only-12520"
    WANDB_ID=s2imdcvlmcc12mccopyfinal1252020260817
    ;;
  *)
    echo "unsupported CASE=$CASE" >&2
    exit 2
    ;;
esac

cd "$REPO"
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a
# Sbatch can inherit a stale Lmod shell function that points at a login-node
# path absent on compute nodes. Repair that pointer before loading CUDA.
if [[ ! -x "${LMOD_CMD:-}" && -x /opt/ohpc/admin/lmod/lmod/libexec/lmod ]]; then
  export LMOD_CMD=/opt/ohpc/admin/lmod/lmod/libexec/lmod
  export LMOD_SETTARG_CMD=:
fi
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
: "${CUDA_HOME:?cuda/13.0.0 module did not set CUDA_HOME}"

export DS_SKIP_CUDA_CHECK=1
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=vd-dataset-comparison-siglip2-naflex
export WANDB_JOB_TYPE="arm-c-copy-$CASE"
export WANDB_NAME="arm-c-copy-final-only-$CASE-12520/distillation"
export WANDB_TAGS="$CASE,arm-c-copy,final-only,vision-distill,siglip2-naflex,28-layer,matched-12.82m-images,equal-image-mixture,dataset-comparison"
export WANDB_RUN_ID="$WANDB_ID"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

echo "[stage1-dataset-mixture] case=$CASE start=$(date -Is) node=$(hostname) target_step=12520"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn "$CONFIG"
echo "[stage1-dataset-mixture] case=$CASE end=$(date -Is)"
