#!/usr/bin/env bash
#SBATCH --job-name=p-early-read-sink
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# The sink check (README, The sink check) on one checkpoint's two-pass path, on a MIG slice:
#   REPO=<frozen checkout> devtools/submit.sh eval --time=00:40:00 \
#     experiments/2026-11-10-p-early-read-arms/sink_check.sh <arm> <checkpoint> <sha256> <out root>
# Writes <out root>/<arm>/coco1000-sink-swap.json and checkpoint-<job>.txt.
set -euo pipefail
ARM=${1:?arm}
CHECKPOINT=${2:?checkpoint}
SHA=${3:?model.safetensors sha256}
OUT=${4:?out root}/$ARM
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
mkdir -p "$OUT"
actual=$(sha256sum "$CHECKPOINT/model.safetensors" | cut -d' ' -f1)
if [[ "$actual" != "$SHA" ]]; then
  echo "[sink] $CHECKPOINT/model.safetensors sha256 $actual, expected $SHA" >&2
  exit 3
fi
echo "$ARM $CHECKPOINT sha256 $actual commit $(cat "$REPO/COMMIT" 2>/dev/null || git -C "$REPO" rev-parse HEAD)" > "$OUT/checkpoint-${SLURM_JOB_ID:-local}.txt"
start=$SECONDS
python -u experiments/2026-11-10-p-early-read-arms/sink_check.py "$CHECKPOINT" "$VLM_COCO1000" \
  "$OUT/coco1000-sink-swap.json" --allow-unverified-overlap --workers 1 --self-distill-path two_pass
echo "[sink] $ARM done in $((SECONDS - start)) s"
