#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-direct-matched-20260906/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-direct-matched-20260906/logs/%x-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
# The campaign root is required: the old hard-coded root holds the finished
# 2026-09-06 runs, and a full relaunch there resumed and overwrote them.
ROOT=${DIRECT_CAPTION_ROOT:?set DIRECT_CAPTION_ROOT to a new campaign directory}
ARM=${1:?ce|distill}
MODE=${2:?smoke|resume-smoke|full}
case "$ARM" in
  ce) DISTILL=false ;;
  distill) DISTILL=true ;;
  *) exit 2 ;;
esac
OVERRIDES=()
case "$MODE" in
  smoke) OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[2,3]') ;;
  resume-smoke) OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[2,3]' "trainer.resume_from_checkpoint=$ROOT/$ARM/smoke-matched/checkpoint-2") ;;
  full) ;;
  *) exit 2 ;;
esac
OUTPUT="$ROOT/$ARM/$MODE"
if [[ "$MODE" != full ]]; then OUTPUT="$OUTPUT-matched"; fi
cd "$REPO"
source devtools/run_dir_guard.sh
guard_run_dir "$OUTPUT" "$(if [[ "$MODE" == full ]]; then echo 22667; else echo 3; fi)"
mkdir -p "$OUTPUT" "$ROOT/wandb"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_MODE=offline WANDB_DIR="$ROOT/wandb"
export WANDB_PROJECT=small-vlm WANDB_RUN_GROUP=caption-direct-matched-20260906
source .venv/bin/activate
source devtools/launcher_provenance.sh
write_provenance "$OUTPUT"
.venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn exp-native-direct-caption-full "model.visual_distill.enabled=$DISTILL" \
  "trainer.output_dir=$OUTPUT" "trainer.run_name=direct-$ARM-$MODE" \
  "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}"
