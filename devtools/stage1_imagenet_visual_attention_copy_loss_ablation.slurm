#!/usr/bin/env bash
#SBATCH --job-name=vd-attn-loss
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/visual-attention-copy-loss-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/visual-attention-copy-loss-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
: "${ATTENTION_LOSS_EXPERIMENT:?set ATTENTION_LOSS_EXPERIMENT}"

case "$ATTENTION_LOSS_EXPERIMENT" in
  cosine-final) LABEL=visual-attention-copy-cosine ;;
  cosine-layerwise) LABEL=visual-attention-copy-layerwise-cosine ;;
  mse-final) LABEL=visual-attention-copy-mse ;;
  mse-layerwise) LABEL=visual-attention-copy-layerwise-mse ;;
  standardized-mse-final) LABEL=visual-attention-copy-online-standardized-mse ;;
  standardized-mse-layerwise) LABEL=visual-attention-copy-layerwise-online-standardized-mse ;;
  cosine-mse-final) LABEL=visual-attention-copy-cosine-mse ;;
  cosine-mse-layerwise) LABEL=visual-attention-copy-layerwise-cosine-mse ;;
  *)
    echo "unsupported ATTENTION_LOSS_EXPERIMENT=$ATTENTION_LOSS_EXPERIMENT" >&2
    exit 2
    ;;
esac

CONFIG="exp-native-qwen3-siglip2-naflex-$LABEL-imagenet-s1"
RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-$LABEL"
RUN_ID="s2nim10${LABEL//-/}20260830"

cd "$REPO"
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0

export DS_SKIP_CUDA_CHECK=1
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=vd-imagenet-siglip2-naflex-attention-loss-ablation
export WANDB_JOB_TYPE="$LABEL"
export WANDB_NAME="$LABEL/distillation"
export WANDB_TAGS="imagenet,arm-e,training,vision-distill,siglip2-naflex,28-layer,10ep,text-copy-init,visual-attention,loss-ablation,$ATTENTION_LOSS_EXPERIMENT"
export WANDB_RUN_ID="$RUN_ID"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

echo "[stage1-$LABEL] start=$(date -Is) node=$(hostname) experiment=$ATTENTION_LOSS_EXPERIMENT target_step=12520"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn "$CONFIG"
echo "[stage1-$LABEL] end=$(date -Is)"
