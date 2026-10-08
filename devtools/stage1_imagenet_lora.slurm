#!/usr/bin/env bash
#SBATCH --job-name=vlm-rslora
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/rslora-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/rslora-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CONFIG=exp-native-qwen3-siglip2-naflex-arm-lora-imagenet-s1
MODE=${MODE:-full}
LORA_ALPHA=${LORA_ALPHA:-8}

case "$MODE" in
  calibration)
    MAX_STEPS=200
    RUN="$ROOT/calibration-siglip2-naflex-imagenet-arm-lora-r64-alpha${LORA_ALPHA}"
    EXTRA_OVERRIDES=(
      trainer.max_steps=200
      trainer.save_steps=200
      'trainer.milestone_save_steps=[200]'
      trainer.save_total_limit=2
      model.visual_distill.visualization_steps=0
    )
    ;;
  full)
    MAX_STEPS=12520
    RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-lora-r64"
    EXTRA_OVERRIDES=()
    ;;
  *)
    echo "MODE must be calibration or full, got $MODE" >&2
    exit 2
    ;;
esac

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
export WANDB_RUN_GROUP=vd-imagenet-siglip2-naflex-rslora
export WANDB_JOB_TYPE="arm-lora-r64-${MODE}"
export WANDB_NAME="arm-lora-r64-alpha${LORA_ALPHA}/${MODE}"
export WANDB_TAGS="imagenet,arm-lora,rs-lora,training,vision-distill,siglip2-naflex,28-layer,rank-64,alpha-${LORA_ALPHA},${MODE}"
export WANDB_RUN_ID="s2nimrslorar64a${LORA_ALPHA}${MODE}20260813"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

echo "[stage1-rslora] start=$(date -Is) node=$(hostname) mode=$MODE rank=64 alpha=$LORA_ALPHA target_step=$MAX_STEPS"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn "$CONFIG" \
  model.visual_distill.lora_alpha="$LORA_ALPHA" \
  trainer.run_name="arm-lora-r64-alpha${LORA_ALPHA}/${MODE}" \
  trainer.output_dir="$RUN" \
  hydra.run.dir="$RUN/hydra" \
  "${EXTRA_OVERRIDES[@]}"
echo "[stage1-rslora] end=$(date -Is)"
