#!/usr/bin/env bash
#SBATCH --job-name=replay-validation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=01:00:00
# Replay the first 300 optimizer steps of the fp32 precision-control control arm and
# compare its loss and grad-norm curves with Tillicum's recorded runs of the same slice
# shape (devtools/compare_replay_curves.py, docs/clusters/validation.md):
#
#   devtools/submit.sh train devtools/replay_validation.slurm <name> [hydra overrides...]
#   devtools/submit.sh train --gpus=1 --cpus-per-task=8 --mem=150G --qos=<short QoS> \
#     devtools/replay_validation.slurm <name>
#
# The run keeps the control arm's full 22667-step schedule (so the LR warm-up matches)
# and a global batch of 8 x 8000 tokens per optimizer step: GA = 8 / GPUs, so 1, 2, 4 or
# 8 GPUs per job, each a separate shape (`<GPUs>xgpu-ga<GA>`) with its own token stream.
# The data loader runs the config's 8 workers per rank on every cluster, because the
# worker count is part of the sample order. The data are those the profile names: the
# local copy, or the Azure stream with VLM_RECAP_WDS=yiming/encoder-recap-clean-v1; the
# token stream is the same either way. Trailing arguments are Hydra overrides.
# COMPARE=0 skips the comparison (for recording a new reference run).
set -euo pipefail
NAME=${1:?replay name}
shift
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/replay-validation
RUN="$ROOT/$NAME-${SLURM_JOB_ID:-local}"
OUT="$RUN/out"
CODE="$RUN/code"
if [ -e "$RUN" ]; then echo "$RUN exists; pick a new name" >&2; exit 2; fi
mkdir -p "$OUT" "$CODE" "$ROOT/cache"
rsync -a --exclude __pycache__ "$REPO/src" "$REPO/devtools" "$CODE/"
vlm_load_modules
source "$VLM_VENV/bin/activate"
source "$CODE/devtools/launcher_provenance.sh"
write_provenance "$RUN"
export PYTHONPATH="$CODE/src:$CODE/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export TRITON_CACHE_DIR="$ROOT/cache/triton" TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor"
export VLM_GIT_COMMIT="${VLM_GIT_COMMIT:-$(git -C "$REPO" rev-parse HEAD)}"
GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
case "$GPUS" in
  1 | 2 | 4 | 8) GA=$((8 / GPUS)) ;;
  *) echo "replay needs 1, 2, 4 or 8 GPUs, got $GPUS" >&2; exit 2 ;;
esac
SHAPE="${GPUS}xgpu-ga${GA}"
nvidia-smi -L > "$RUN/gpus.txt"
echo "shape=$SHAPE cluster=$VLM_CLUSTER host=$(hostname) commit=$VLM_GIT_COMMIT overrides=$*" | tee "$RUN/meta.txt"
vlm_wandb_env "$OUT" "replay-$NAME" replay-validation
# The segment stop saves checkpoint-300 and ends the run; nothing else is saved.
export VLM_SEGMENT_STEPS=300
cd "$CODE"
torchrun --standalone --nproc_per_node="$GPUS" devtools/train_precision_control.py \
  --parameter-storage fp32 -cn exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full \
  trainer.output_dir="$OUT" trainer.run_name="$WANDB_NAME" \
  trainer.max_steps=22667 trainer.gradient_accumulation_steps="$GA" trainer.save_steps=100000 \
  "trainer.milestone_save_steps=[]" trainer.save_total_limit=1 dataset.num_workers=8 \
  hydra.run.dir="$OUT/hydra" "$@" 2>&1 | tee "$RUN/train.log"
cp "$OUT/checkpoint-300/trainer_state.json" "$RUN/trainer_state-300.json"
rm -rf "$OUT"/checkpoint-*
if [ "${COMPARE:-1}" = "1" ]; then
  python devtools/compare_replay_curves.py "$RUN/train.log" --shape "$SHAPE" \
    --json-out "$RUN/replay-compare.json" | tee "$RUN/replay-compare.txt"
fi
