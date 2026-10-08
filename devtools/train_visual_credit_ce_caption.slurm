#!/usr/bin/env bash
#SBATCH --job-name=visual-credit-ce
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-visual-credit-ce-20260827/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-visual-credit-ce-20260827/logs/train-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-visual-credit-ce-20260827
MODE=${VISUAL_CREDIT_MODE:-full}
ARM=${VISUAL_CREDIT_ARM:-weighted}
NUM_GPUS=${VISUAL_CREDIT_NUM_GPUS:-4}

case "$ARM" in
  weighted)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-visual-credit-ce-caption-full
    ;;
  control)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-visual-credit-control-caption-full
    ;;
  *)
    echo "VISUAL_CREDIT_ARM must be weighted or control, got $ARM" >&2
    exit 2
    ;;
esac

RUN=${VISUAL_CREDIT_RUN:-$ROOT/$ARM-$MODE}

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
export VLM_DISABLE_CUDNN_SDPA=1
export VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=visual-credit-ce-20260827
export WANDB_JOB_TYPE=caption-sft
export WANDB_NAME="visual-credit/$ARM/$MODE"
export WANDB_TAGS="strict-native,visual-credit,$ARM,continued-retention,arm-c-copy"
export WANDB_RUN_ID="${VISUAL_CREDIT_WANDB_RUN_ID:-visual-credit-$ARM-$MODE-20260827}"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$ROOT/logs" "$WANDB_DIR" "$MSC_CACHE_DIR"

overrides=(
  trainer.output_dir="$RUN"
  hydra.run.dir="$RUN/hydra"
)
if [[ "$MODE" == smoke ]]; then
  [[ "$ARM" == weighted ]] || { echo "smoke is only defined for weighted" >&2; exit 2; }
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
  [[ "$ARM" == weighted ]] || { echo "resume-smoke is only defined for weighted" >&2; exit 2; }
  export WANDB_MODE=disabled
  overrides+=(
    trainer.max_steps=4
    trainer.save_steps=4
    trainer.milestone_save_steps=[4]
    trainer.save_total_limit=3
    trainer.report_to=none
    trainer.resume_from_checkpoint="$RUN/checkpoint-3"
  )
elif [[ "$MODE" == full ]]; then
  overrides+=(
    trainer.max_steps=22667
    trainer.save_steps=5000
    trainer.milestone_save_steps=[100,500,1000,5000,10000,15000,20000,22667]
    trainer.save_total_limit=12
    trainer.resume_from_checkpoint=null
  )
elif [[ "$MODE" == resume-full ]]; then
  RESUME_CHECKPOINT=${VISUAL_CREDIT_RESUME_CHECKPOINT:?set VISUAL_CREDIT_RESUME_CHECKPOINT}
  overrides+=(
    trainer.max_steps=22667
    trainer.save_steps=5000
    trainer.milestone_save_steps=[5000,10000,15000,20000,22667]
    trainer.save_total_limit=12
    trainer.resume_from_checkpoint="$RESUME_CHECKPOINT"
  )
else
  echo "VISUAL_CREDIT_MODE must be smoke, resume-smoke, full, or resume-full" >&2
  exit 2
fi

echo "visual-credit arm=$ARM mode=$MODE run=$RUN job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  devtools/run_vlm_with_sdpa_backend.py -cn "$CONFIG" \
  "${overrides[@]}" \
  "$@"
echo "visual-credit completed $(date -Is)"
