#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/read-aware-and-q-reallocation-20260907/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/read-aware-and-q-reallocation-20260907/logs/%x-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/read-aware-and-q-reallocation-20260907
ARM=${1:?read-aware|q-reallocation}
STAGE=${2:?stage1|stage2}
MODE=${3:?full|smoke|resume-smoke}
case "$ARM:$STAGE" in read-aware:stage1|read-aware:stage2|q-reallocation:stage1|q-reallocation:stage2) ;; *) exit 2;; esac
OUTPUT="$ROOT/$ARM/$STAGE"
OVERRIDES=()
if [[ "$MODE" != full ]]; then
  OUTPUT="$OUTPUT-$MODE"
  OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[2,3]')
  if [[ "$STAGE" == stage2 ]]; then
    if [[ "$ARM" == read-aware ]]; then
      OVERRIDES+=("trainer.from_pretrained=$ROOT/$ARM/stage1-smoke/checkpoint-3")
    else
      OVERRIDES+=("model.vision_distill_transplant.checkpoint=$ROOT/$ARM/stage1-smoke/checkpoint-3")
    fi
  fi
  if [[ "$MODE" == resume-smoke ]]; then
    OVERRIDES+=("trainer.resume_from_checkpoint=$ROOT/$ARM/$STAGE-smoke/checkpoint-2")
  elif [[ "$MODE" != smoke ]]; then exit 2; fi
fi
mkdir -p "$OUTPUT" "$ROOT/wandb"
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src" HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_MODE=offline WANDB_DIR="$ROOT/wandb" WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=read-aware-and-q-reallocation-20260907
.venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "exp-$ARM-$STAGE" "trainer.output_dir=$OUTPUT" \
  "trainer.run_name=$ARM-$STAGE-$MODE" "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}"
