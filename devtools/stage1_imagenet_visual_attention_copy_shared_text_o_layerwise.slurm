#!/usr/bin/env bash
#SBATCH --job-name=vd-attn-sharedo-lw
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
# Account, partition, QOS and the log path come from the sbatch line: $VLM_SBATCH_TRAIN
# from the cluster profile plus --output (docs/clusters/TEMPLATE.md).

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT
RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-shared-text-o-layerwise"
CONFIG=exp-native-qwen3-siglip2-naflex-visual-attention-copy-shared-text-o-layerwise-imagenet-s1
MODE=${1:-full}

cd "$REPO"
source "$VLM_VENV/bin/activate"
vlm_load_secrets
vlm_load_modules

export DS_SKIP_CUDA_CHECK=1
export PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Named and tagged like every training run; the id follows the run directory,
# so a requeued job resumes its own W&B run and no other.
vlm_wandb_env "$ROOT/wandb" visual-attention-copy-shared-text-o-layerwise vd-imagenet-siglip2-naflex-10ep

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
  -m vlm -cn "$CONFIG" \
  trainer.output_dir="$RUN" hydra.run.dir="$RUN/hydra" "${EXTRA_ARGS[@]}"
echo "[stage1-attn-copy-shared-o] end=$(date -Is)"
