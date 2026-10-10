#!/usr/bin/env bash
#SBATCH --job-name=vd-attn17b-lw
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/visual-attention-copy-layerwise-qwen3-1.7b-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/visual-attention-copy-layerwise-qwen3-1.7b-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b"
CONFIG=exp-native-qwen3-siglip2-naflex-visual-attention-copy-layerwise-qwen3-1.7b-imagenet-s1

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
export WANDB_JOB_TYPE=visual-attention-copy-layerwise-qwen3-1.7b
export WANDB_NAME=visual-attention-copy-layerwise-qwen3-1.7b/distillation
export WANDB_TAGS=imagenet,arm-e,vision-distill,siglip2-naflex,qwen3-1.7b,28-layer,10ep,text-copy-init,visual-attention,layerwise-distillation,width-scaling
export WANDB_RUN_ID=s2nim10attncopylayerwiseqwen317b20260904
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

EXTRA_ARGS=()
TARGET_STEP=12520
if [[ "${SMOKE:-0}" == "1" ]]; then
  SMOKE_RUN="$ROOT/smoke-siglip2-naflex-imagenet-visual-attention-copy-layerwise-qwen3-1.7b-$SLURM_JOB_ID"
  mkdir -p "$SMOKE_RUN"
  export WANDB_MODE=disabled
  TARGET_STEP="${SMOKE_STEPS:-1}"
  EXTRA_ARGS+=(
    trainer.max_steps="$TARGET_STEP"
    trainer.save_steps="$TARGET_STEP"
    "trainer.milestone_save_steps=[$TARGET_STEP]"
    trainer.gradient_accumulation_steps="${SMOKE_ACCUM:-1}"
    trainer.output_dir="$SMOKE_RUN"
    hydra.run.dir="$SMOKE_RUN/hydra"
  )
fi

requeue_before_timeout() {
  echo "[stage1-attn-copy-layerwise-qwen3-1.7b] requeue=$(date -Is) job=$SLURM_JOB_ID"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue_before_timeout USR1

echo "[stage1-attn-copy-layerwise-qwen3-1.7b] start=$(date -Is) node=$(hostname) target_step=$TARGET_STEP smoke=${SMOKE:-0}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn "$CONFIG" "${EXTRA_ARGS[@]}"
echo "[stage1-attn-copy-layerwise-qwen3-1.7b] end=$(date -Is)"
