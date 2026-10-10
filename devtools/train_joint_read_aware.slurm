#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=20:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/joint-read-aware-20260907/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/joint-read-aware-20260907/logs/%x-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/joint-read-aware-20260907
STAGE=${1:?stage1|stage2}
MODE=${2:?full|smoke|resume-smoke}
case "$STAGE" in stage1|stage2) ;; *) exit 2;; esac
OUTPUT="$ROOT/$STAGE"
OVERRIDES=()
if [[ "$MODE" != full ]]; then
  OUTPUT="$OUTPUT-$MODE"
  OVERRIDES+=(trainer.max_steps=6 'trainer.milestone_save_steps=[2,6]')
  if [[ "$STAGE" == stage2 ]]; then
    OVERRIDES+=("trainer.from_pretrained=$ROOT/stage1-smoke/checkpoint-6")
  fi
  if [[ "$MODE" == resume-smoke ]]; then
    OVERRIDES+=("trainer.resume_from_checkpoint=$ROOT/$STAGE-smoke/checkpoint-2")
  elif [[ "$MODE" != smoke ]]; then exit 2; fi
fi
mkdir -p "$OUTPUT" "$ROOT/wandb"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src" HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_MODE=offline WANDB_DIR="$ROOT/wandb" WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=joint-read-aware-20260907
.venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "exp-joint-read-aware-$STAGE" "trainer.output_dir=$OUTPUT" \
  "trainer.run_name=joint-read-aware-$STAGE-$MODE" "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}" "${@:3}"
