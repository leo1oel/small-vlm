#!/usr/bin/env bash
#SBATCH --job-name=vd-attn-sharedo-lw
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
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/visual-attention-copy-shared-text-o-layerwise-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/visual-attention-copy-shared-text-o-layerwise-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-shared-text-o-layerwise"
CONFIG=exp-native-qwen3-siglip2-naflex-visual-attention-copy-shared-text-o-layerwise-imagenet-s1
MODE=${1:-full}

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
export WANDB_RUN_GROUP=vd-imagenet-siglip2-naflex-10ep
export WANDB_JOB_TYPE=visual-attention-copy-shared-text-o-layerwise
export WANDB_NAME=visual-attention-copy-shared-text-o-layerwise/distillation
export WANDB_TAGS=imagenet,arm-e,vision-distill,siglip2-naflex,28-layer,10ep,text-copy-init,visual-qkv,frozen-text-o,layerwise-distillation,write-compatible
export WANDB_RUN_ID=s2nim10attncopysharedolw20260904
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"

EXTRA_ARGS=()
TARGET_STEP=12520
case "$MODE" in
  full) ;;
  smoke)
    RUN="$ROOT/smoke-siglip2-naflex-imagenet-visual-attention-copy-shared-text-o-layerwise"
    TARGET_STEP="${SMOKE_STEPS:-1}"
    export WANDB_MODE=disabled
    EXTRA_ARGS+=(
      trainer.max_steps="$TARGET_STEP"
      trainer.save_steps="$TARGET_STEP"
      "trainer.milestone_save_steps=[$TARGET_STEP]"
      trainer.gradient_accumulation_steps=1
      trainer.output_dir="$RUN"
      hydra.run.dir="$RUN/hydra"
    )
    ;;
  *) echo "usage: sbatch $0 {smoke|full}" >&2; exit 2 ;;
esac
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

requeue_before_timeout() {
  echo "[stage1-attn-copy-shared-o] requeue=$(date -Is) job=$SLURM_JOB_ID"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue_before_timeout USR1

echo "[stage1-attn-copy-shared-o] start=$(date -Is) node=$(hostname) mode=$MODE target_step=$TARGET_STEP"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn "$CONFIG" "${EXTRA_ARGS[@]}"
echo "[stage1-attn-copy-shared-o] end=$(date -Is)"
