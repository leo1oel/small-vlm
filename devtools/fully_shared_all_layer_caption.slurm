#!/usr/bin/env bash
#SBATCH --job-name=fsal-caption
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/caption-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825/logs/caption-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/fully-shared-all-layer-primary-20260825
CONFIG=exp-native-qwen3-siglip2-naflex-fully-shared-all-layer-caption-pilot
MODE=${FULLY_SHARED_CAPTION_MODE:-pilot}
RUN=${FULLY_SHARED_CAPTION_RUN:-$ROOT/caption-$MODE}
STAGE1_CHECKPOINT=${VISION_DISTILL_CHECKPOINT:-$ROOT/stage1-pilot/checkpoint-1252}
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
export MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
export VISION_DISTILL_CHECKPOINT="$STAGE1_CHECKPOINT"
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=fully-shared-all-layer-primary-20260825
export WANDB_JOB_TYPE=caption-sft
export WANDB_NAME="fully-shared-all-layer/caption-$MODE"
export WANDB_TAGS=fully-shared,no-visual-expert,all-layer,exact-readout,caption-ce,siglip2-naflex
export WANDB_RUN_ID="${FULLY_SHARED_WANDB_RUN_ID:-fsal-caption-$MODE-20260825}"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$ROOT/logs" "$WANDB_DIR" "$MSC_CACHE_DIR"

overrides=(
  model.vision_distill_transplant.checkpoint="$STAGE1_CHECKPOINT"
  trainer.output_dir="$RUN"
  hydra.run.dir="$RUN/hydra"
)
if [[ "$MODE" == smoke ]]; then
  export WANDB_MODE=disabled
  overrides+=(
    trainer.max_steps=3
    trainer.save_steps=3
    trainer.milestone_save_steps=[3]
    trainer.save_total_limit=2
    trainer.report_to=none
    trainer.resume_from_checkpoint=null
  )
elif [[ "$MODE" == resume-smoke ]]; then
  export WANDB_MODE=disabled
  overrides+=(
    trainer.max_steps=4
    trainer.save_steps=4
    trainer.milestone_save_steps=[4]
    trainer.save_total_limit=3
    trainer.report_to=none
    trainer.resume_from_checkpoint="$RUN/checkpoint-3"
  )
elif [[ "$MODE" == pilot ]]; then
  overrides+=(trainer.resume_from_checkpoint=null)
elif [[ "$MODE" == full ]]; then
  overrides+=(
    trainer.max_steps=22667
    trainer.save_steps=5000
    trainer.milestone_save_steps=[100,500,1000,5000,10000,15000,20000,22667]
    trainer.save_total_limit=12
    trainer.resume_from_checkpoint=null
    trainer.run_name=fully-shared-all-layer-primary-20260825/caption-full
  )
else
  echo "FULLY_SHARED_CAPTION_MODE must be smoke, resume-smoke, pilot, or full, got $MODE" >&2
  exit 2
fi

echo "caption mode=$MODE run=$RUN stage1=$STAGE1_CHECKPOINT job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  -m vlm -cn "$CONFIG" \
  "${overrides[@]}" \
  "$@"
echo "caption completed $(date -Is)"
