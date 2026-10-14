#!/usr/bin/env bash
#SBATCH --job-name=precision-control
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
# Stage-2 caption training of the precision-control arms on 4 GPUs of one node.
# Submit through the cluster profile, from a checkout at the spec's commit:
#   PRECISION_CONTROL_ROOT=$VLM_RUNS_ROOT/<id> VLM_EXPERIMENT=<id> VLM_ARM=<arm> \
#     devtools/submit.sh train devtools/train_precision_control.slurm <control|conditional> <fp32|bf16_legacy> <smoke|resume-check|full>
# The effective batch (8000 tokens x GA 2 x 4 ranks) is part of the experiment, so a full
# run needs exactly 4 GPUs. NPROC (default 4) is the torchrun rank count; only smoke and
# resume-check may use fewer, for a short QoS that allows one GPU (NPROC=1 --gpus=1).
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
# The campaign root is required: precision-controls-20261006 holds the four
# finished runs, so a fixed default would resume them instead of starting afresh.
ROOT=${PRECISION_CONTROL_ROOT:?set PRECISION_CONTROL_ROOT to a new campaign directory}
ARM=${1:?control or conditional}
PRECISION=${2:?fp32 or bf16_legacy}
MODE=${3:?smoke, resume-check or full}
case "$ARM" in
  control) CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full ;;
  conditional) CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-caption-full ;;
  *) exit 2 ;;
esac
case "$PRECISION" in fp32|bf16_legacy) ;; *) exit 2 ;; esac
# Smoke retains the full schedule horizon and stops after four updates. Its
# artifacts are separate from full training. Every mode refuses a directory that
# already holds checkpoints unless RESUME=1 (resume-check's second invocation).
case "$MODE" in
  smoke|resume-check) export VLM_SEGMENT_STEPS=4; MILESTONES='[0]'; SAVE=1000 ;;
  full) MILESTONES='[0,1000,5000,10000,20000,22667]'; SAVE=1000 ;;
  *) exit 2 ;;
esac
OUT="$ROOT/$ARM/$PRECISION/$MODE"
NPROC=${NPROC:-4}
if [[ "$MODE" == full && "$NPROC" != 4 ]]; then
  echo "a full run needs 4 ranks (NPROC=$NPROC): the effective batch is part of the experiment" >&2
  exit 2
fi
MAX_STEPS=22667
cd "$REPO"
source devtools/run_dir_guard.sh
guard_run_dir "$OUT" "$MAX_STEPS"
mkdir -p "$OUT"
vlm_load_modules
# VLM_VENV selects the library env, built from uv.lock (the cluster profile's default);
# a campaign begun on an older env sets VLM_VENV to that env to continue on it.
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
vlm_wandb_env "$OUT" "precision-$ARM-$PRECISION-$MODE"
sha256sum src/vlm/models/modeling_vlm.py src/vlm/models/image_processing_raw.py \
  src/vlm/train/train.py src/vlm/train/optimizer.py src/vlm/train/vlm_trainer.py \
  src/vlm/train/throughput.py src/vlm/models/xmodal_mask.py \
  devtools/train_precision_control.py > "$OUT/source-sha256-${SLURM_JOB_ID}.txt"
source devtools/launcher_provenance.sh
write_provenance "$OUT"
torchrun --standalone --nproc_per_node="$NPROC" devtools/train_precision_control.py \
  --parameter-storage "$PRECISION" -cn "$CONFIG" \
  trainer.output_dir="$OUT" trainer.run_name="$WANDB_NAME" \
  trainer.max_steps="$MAX_STEPS" trainer.save_steps="$SAVE" "trainer.milestone_save_steps=$MILESTONES" \
  trainer.save_total_limit=3 hydra.run.dir="$OUT/hydra"
