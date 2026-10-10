#!/usr/bin/env bash
#SBATCH --job-name=arme-external-caption
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-external-arm-e-encoder-20260830/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-external-arm-e-encoder-20260830/logs/train-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
# The default is a fresh directory per Slurm job, so a default submission never
# resumes the finished 2026-08-30 run; a requeue keeps its job id and resumes.
# Continue an existing run with ARME_ENCODER_RUN_DIR=<dir> RESUME=1.
RUN_DIR="${ARME_ENCODER_RUN_DIR:-/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-external-arm-e-encoder-native-contract/job-${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}}"
MODE="${ARME_ENCODER_RUN_MODE:-train}"
# Defaults match the native ARM-E contract (4 GPUs x GA 2 x 8k tokens = 64k per
# step), so the external baseline replays the native runs' data stream. The
# 2026-08-30 run used 2 x 2 x 12k = 48k and saw 25% fewer images.
TOKEN_BUDGET="${ARME_ENCODER_TOKEN_BUDGET:-8000}"
MAX_STEPS="${ARME_ENCODER_MAX_STEPS:-22667}"
GPUS_PER_NODE="${ARME_ENCODER_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-4}}"
if ((GPUS_PER_NODE < 1 || 8 % GPUS_PER_NODE != 0)); then
  echo "GPUS_PER_NODE must be a positive divisor of the 8 microbatches per step (4 GPUs x GA 2), got $GPUS_PER_NODE" >&2
  exit 2
fi
GRAD_ACCUM="${ARME_ENCODER_GRAD_ACCUM:-$((8 / GPUS_PER_NODE))}"
EXTRA_OVERRIDES=("$@")

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env
set +a

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
mkdir -p "$RUN_DIR" "$MSC_CACHE_DIR" \
  /gpfs/scrubbed/jiawei/vision-distill-stage1/caption-external-arm-e-encoder-20260830/logs

export WANDB_ENTITY="${WANDB_ENTITY:-leonardo666-tsinghua-university}"
export WANDB_PROJECT="${WANDB_PROJECT:-small-vlm}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-arm-e-external-encoder-caption}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-caption-sft}"
export WANDB_NAME="${WANDB_NAME:-control/external-arm-e-encoder-recap-full}"
export WANDB_TAGS="${WANDB_TAGS:-control,external-encoder,arm-e,visual-attention,stage1-distill,naflex,caption-sft}"
export WANDB_DIR="${WANDB_DIR:-$RUN_DIR/wandb}"
# One W&B run per run directory, so a resume continues it and a new run never
# appends to the 2026-08-30 run.
export WANDB_RUN_ID="${WANDB_RUN_ID:-external-arm-e-encoder-recap-$(printf %s "$RUN_DIR" | sha256sum | cut -c1-12)}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"
mkdir -p "$WANDB_DIR"

run_train() {
  local budget="$1"
  shift
  python -u -m torch.distributed.run \
    --standalone \
    --nproc_per_node "$GPUS_PER_NODE" \
    -m vlm -cn exp-qwen3-arm-e-encoder-recap-caption \
    dataset.batch_token_budget="$budget" \
    dataset.num_workers=8 \
    trainer.gradient_accumulation_steps="$GRAD_ACCUM" \
    trainer.resume_from_checkpoint=null \
    trainer.from_pretrained=null \
    "$@"
}

echo "node=$(hostname) job=${SLURM_JOB_ID} mode=$MODE gpus=$GPUS_PER_NODE grad_accum=$GRAD_ACCUM start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [[ "$MODE" == probe ]]; then
  export WANDB_MODE=disabled
  probe_dir="$RUN_DIR/smoke-${SLURM_JOB_ID}"
  mkdir -p "$probe_dir"
  run_train "$TOKEN_BUDGET" \
    trainer.max_steps=3 \
    trainer.report_to=none \
    trainer.save_strategy=no \
    trainer.milestone_save_steps=[] \
    trainer.output_dir="$probe_dir" \
    hydra.run.dir="$probe_dir/hydra" \
    "${EXTRA_OVERRIDES[@]}"
  echo "ARME_EXTERNAL_CAPTION_SMOKE_SUCCESS token_budget=$TOKEN_BUDGET" | tee "$probe_dir/result.txt"
  exit 0
fi

source "$REPO/devtools/run_dir_guard.sh"
guard_run_dir "$RUN_DIR" "$MAX_STEPS"
source "$REPO/devtools/launcher_provenance.sh"
write_provenance "$RUN_DIR"
echo "[train] token_budget=$TOKEN_BUDGET max_steps=$MAX_STEPS output=$RUN_DIR"
run_train "$TOKEN_BUDGET" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.output_dir="$RUN_DIR" \
  hydra.run.dir="$RUN_DIR/hydra" \
  "${EXTRA_OVERRIDES[@]}"
echo "end=$(date --iso-8601=seconds)"
