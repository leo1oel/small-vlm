#!/usr/bin/env bash
#SBATCH --job-name=armc-stage1b-interface
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/armc-stage1b-interface-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/armc-stage1b-interface-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN=${ARMC_STAGE1B_RUN:-$ROOT/caption-arm-c-stage1b-attention-interface-100}
CONFIG=${ARMC_STAGE1B_CONFIG:-exp-native-qwen3-arm-c-stage1b-attention-interface}
NUM_GPUS=${ARMC_STAGE1B_NUM_GPUS:-2}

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
export WANDB_MODE=disabled
export VISION_DISTILL_CHECKPOINT="${VISION_DISTILL_CHECKPOINT:-$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy/checkpoint-12520}"
mkdir -p "$RUN" "$ROOT/logs" "$MSC_CACHE_DIR"

echo "node=$(hostname) job=$SLURM_JOB_ID start=$(date --iso-8601=seconds)"
echo "student_stage1=$VISION_DISTILL_CHECKPOINT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  -m vlm -cn "$CONFIG" \
  trainer.output_dir="$RUN" \
  hydra.run.dir="$RUN/hydra" \
  "$@"

echo "end=$(date --iso-8601=seconds)"
