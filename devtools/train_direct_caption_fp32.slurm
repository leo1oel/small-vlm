#!/usr/bin/env bash
#SBATCH --job-name=direct-caption-fp32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=16:00:00
# Caption-direct Stage-2 training, CE alone or CE + direct SigLIP2 distillation, with fp32
# master weights (the 2026-10-07-direct-caption-fp32 experiment; main stores trainable
# parameters in fp32 for every AMP run, and this launcher refuses a run that did not):
#   DIRECT_CAPTION_ROOT=$VLM_RUNS_ROOT/<id> VLM_EXPERIMENT=<id> VLM_ARM=<ce|distill> \
#     devtools/submit.sh train devtools/train_direct_caption_fp32.slurm <ce|distill> <smoke|resume-smoke|full>
# NPROC (default 4) is the torchrun rank count; only a smoke may use fewer, for a short
# QoS that allows one GPU (NPROC=1 with --gpus=1), because the effective batch is per rank.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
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
NPROC=${NPROC:-4}
if [[ "$MODE" == full && "$NPROC" != 4 ]]; then
  echo "a full run needs 4 ranks (NPROC=$NPROC): the effective batch is part of the experiment" >&2
  exit 2
fi
if [[ "$MODE" != full ]]; then OUTPUT="$OUTPUT-matched"; fi
cd "$REPO"
source devtools/run_dir_guard.sh
guard_run_dir "$OUTPUT" "$(if [[ "$MODE" == full ]]; then echo 22667; else echo 3; fi)"
mkdir -p "$OUTPUT" "$ROOT/wandb"
vlm_load_modules
export PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
vlm_wandb_env "$ROOT/wandb" "direct-fp32-$ARM-$MODE"
source "$VLM_VENV/bin/activate"
source devtools/launcher_provenance.sh
write_provenance "$OUTPUT"
torchrun --standalone --nproc_per_node="$NPROC" devtools/run_vlm_with_sdpa_backend.py \
  -cn exp-native-direct-caption-full "model.visual_distill.enabled=$DISTILL" \
  "trainer.output_dir=$OUTPUT" "trainer.run_name=$WANDB_NAME" \
  "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}" 2>&1 | tee "$OUTPUT/train-${SLURM_JOB_ID}.log"
# The point of the fp32 rerun: refuse to call a run done unless the trainable parameters
# were actually promoted to fp32 storage.
grep -E "AMP parameter storage: promoted [1-9][0-9]* trainable" "$OUTPUT/train-${SLURM_JOB_ID}.log"
