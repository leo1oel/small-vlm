#!/usr/bin/env bash
#SBATCH --job-name=fsal-stage1
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/stage1-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/stage1-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825
CONFIG=exp-native-qwen3-siglip2-naflex-fully-shared-all-layer-imagenet-pilot
MODE=${FULLY_SHARED_STAGE1_MODE:-pilot}
RUN=${FULLY_SHARED_STAGE1_RUN:-$ROOT/stage1-$MODE}
NUM_GPUS=${FULLY_SHARED_NUM_GPUS:-4}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a

export DS_SKIP_CUDA_CHECK=1
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=fully-shared-all-layer-primary-20260825
export WANDB_JOB_TYPE=stage1-visual-distillation
export WANDB_NAME="fully-shared-all-layer/stage1-$MODE"
export WANDB_TAGS=fully-shared,no-visual-expert,all-layer,shared-readout,arm-a,siglip2-naflex
export WANDB_RUN_ID="${FULLY_SHARED_WANDB_RUN_ID:-fsal-stage1-$MODE-20260825}"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$ROOT/logs" "$WANDB_DIR"

overrides=(
  trainer.output_dir="$RUN"
  hydra.run.dir="$RUN/hydra"
)
if [[ "$MODE" == smoke ]]; then
  export WANDB_MODE=disabled
  overrides+=(
    trainer.max_steps=3
    trainer.per_device_train_batch_size=8
    trainer.gradient_accumulation_steps=1
    trainer.save_steps=3
    trainer.milestone_save_steps=[3]
    trainer.save_total_limit=2
    trainer.report_to=none
  )
elif [[ "$MODE" == full ]]; then
  overrides+=(
    trainer.max_steps=12520
    trainer.save_steps=1252
    trainer.milestone_save_steps=[100,500,1252,2504,5008,7512,10016,12520]
    trainer.save_total_limit=20
    trainer.run_name=fully-shared-all-layer-primary-20260825/stage1-full
  )
elif [[ "$MODE" != pilot ]]; then
  echo "FULLY_SHARED_STAGE1_MODE must be smoke, pilot, or full, got $MODE" >&2
  exit 2
fi

echo "stage1 mode=$MODE run=$RUN job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  -m vlm -cn "$CONFIG" \
  "${overrides[@]}" \
  "$@"
echo "stage1 completed $(date -Is)"
