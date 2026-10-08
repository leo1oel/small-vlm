#!/usr/bin/env bash
#SBATCH --job-name=rev-native-alt
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-reverse-manifold-alternating-20260826/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-reverse-manifold-alternating-20260826/logs/train-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-reverse-manifold-alternating-20260826
CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-reverse-native-alternating-caption-full
MODE=${REVERSE_NATIVE_MODE:-full}
RUN=${REVERSE_NATIVE_RUN:-$ROOT/$MODE}
NUM_GPUS=${REVERSE_NATIVE_NUM_GPUS:-4}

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
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=reverse-native-alternating-20260826
export WANDB_JOB_TYPE=caption-sft
export WANDB_NAME="reverse-native-alternating/$MODE"
export WANDB_TAGS=strict-native,caption-only-reverse,native-manifold,alternating,arm-c-copy
export WANDB_RUN_ID="${REVERSE_NATIVE_WANDB_RUN_ID:-reverse-native-alt-$MODE-20260826}"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$ROOT/logs" "$WANDB_DIR" "$MSC_CACHE_DIR"

overrides=(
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
elif [[ "$MODE" == full ]]; then
  overrides+=(
    trainer.max_steps=45334
    trainer.save_steps=5000
    trainer.milestone_save_steps=[100,500,1000,5000,10000,15000,20000,25000,30000,35000,40000,45000,45334]
    trainer.save_total_limit=18
    trainer.resume_from_checkpoint=null
  )
elif [[ "$MODE" == resume-full ]]; then
  RESUME_CHECKPOINT=${REVERSE_NATIVE_RESUME_CHECKPOINT:-$ROOT/full/checkpoint-25000}
  LOSS_CHUNK_SIZE=${REVERSE_NATIVE_LOSS_CHUNK_SIZE:-256}
  export VLM_DISABLE_CUDNN_SDPA=1
  export VLM_CHECKPOINT_CHUNKED_CE=${VLM_CHECKPOINT_CHUNKED_CE:-0}
  overrides+=(
    trainer.max_steps=45334
    trainer.save_steps=5000
    trainer.milestone_save_steps=[30000,35000,40000,45000,45334]
    trainer.save_total_limit=18
    trainer.loss_chunk_size="$LOSS_CHUNK_SIZE"
    trainer.resume_from_checkpoint="$RESUME_CHECKPOINT"
  )
else
  echo "REVERSE_NATIVE_MODE must be smoke, resume-smoke, full, or resume-full, got $MODE" >&2
  exit 2
fi

echo "reverse-native mode=$MODE run=$RUN job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  devtools/run_vlm_with_sdpa_backend.py -cn "$CONFIG" \
  "${overrides[@]}" \
  "$@"
echo "reverse-native completed $(date -Is)"
