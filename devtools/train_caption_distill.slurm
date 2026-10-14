#!/usr/bin/env bash
#SBATCH --job-name=caption-distill
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
# Stage-2 caption training with a frozen teacher (docs/clusters/data.md#distillation):
#   visual-effect          CE + the external SigLIP2 VLM's image-caused vocabulary effect
#   visual-credit          caption CE reweighted by the ARM-C encoder VLM's visual credit,
#                          plus final-layer continued Stage-1 retention
#   visual-credit-control  the matched control: uniform CE plus the same retention
#   reverse-native         alternating CE and caption-to-native-L28 alignment
# Account, partition, QOS and the log path come from the sbatch line, normally
# $VLM_SBATCH_TRAIN from the cluster profile plus --output; nothing here is Tillicum's.
#
#   REPO=$PWD CAPTION_DISTILL_ROOT=<new campaign dir> sbatch $VLM_SBATCH_TRAIN \
#     --output=<dir>/%j.out devtools/train_caption_distill.slurm <arm> <smoke|full> [hydra overrides]
#
# full trains on exactly 4 GPUs, the effective batch the recipes were run with. smoke stops
# after 4 optimizer steps of the full schedule, saves, and runs on however many GPUs the job
# holds, so a one-GPU debug job checks the inputs, both teachers and the checkpoint path.
# Trailing arguments are Hydra overrides, e.g. dataset.wds_path=yiming/encoder-recap-clean-v1
# to stream the training data from Azure (with MSC_CONFIG=$REPO/src/vlm/data/msc_config_wds.yaml).

set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/devtools/cluster_env.sh"
# The campaign root is required, so a relaunch never resumes or overwrites finished runs.
ROOT=${CAPTION_DISTILL_ROOT:?set CAPTION_DISTILL_ROOT to a new campaign directory}
ARM=${1:?visual-effect, visual-credit, visual-credit-control or reverse-native}
MODE=${2:?smoke or full}
shift 2
case "$ARM" in
  visual-effect) CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-visual-effect-distill-caption-full MAX_STEPS=22667 ;;
  visual-credit) CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-visual-credit-ce-caption-full MAX_STEPS=22667 ;;
  visual-credit-control) CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-visual-credit-control-caption-full MAX_STEPS=22667 ;;
  reverse-native) CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-reverse-native-alternating-caption-full MAX_STEPS=45334 ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
case "$MODE" in
  smoke) export VLM_SEGMENT_STEPS=4; NPROC=${SLURM_GPUS_ON_NODE:-1}; MODE_OVERRIDES=('trainer.milestone_save_steps=[0]' trainer.save_steps=1000) ;;
  full) NPROC=4; MODE_OVERRIDES=() ;;
  *) echo "MODE must be smoke or full, got $MODE" >&2; exit 2 ;;
esac
OUT="$ROOT/$ARM/$MODE"
cd "$REPO"
source devtools/run_dir_guard.sh
guard_run_dir "$OUT" "$MAX_STEPS"
mkdir -p "$OUT"
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src" HF_HOME="$VLM_HF_HOME" DS_SKIP_CUDA_CHECK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export MSC_CACHE_DIR=${MSC_CACHE_DIR:-$VLM_SCRATCH/msc-cache}
mkdir -p "$MSC_CACHE_DIR"
vlm_wandb_env "$OUT" "$ARM-$MODE" caption-distill
source devtools/launcher_provenance.sh
write_provenance "$OUT"
echo "[caption-distill] arm=$ARM mode=$MODE nproc=$NPROC out=$OUT start=$(date -Is) node=$(hostname)"
torchrun --standalone --nproc_per_node="$NPROC" devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" trainer.output_dir="$OUT" trainer.run_name="$WANDB_NAME" \
  trainer.max_steps="$MAX_STEPS" hydra.run.dir="$OUT/hydra" "${MODE_OVERRIDES[@]}" "$@"
echo "[caption-distill] end=$(date -Is)"
