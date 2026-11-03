#!/usr/bin/env bash
#SBATCH --job-name=image-router-probe
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=04:00:00
set -euo pipefail
# Per-layer skip cost of one checkpoint's LM-pass image rows (image_router_probe.py probe):
#   CHECKPOINT=<dir> EVAL_DIR=<set, e.g. $VLM_COCO1000> OUTPUT=<json> \
#     devtools/submit.sh eval devtools/image_router_probe.slurm
# LIMIT=<n> probes the first n images; STATIC_CURVE=1 adds the cheapest-first static curve
# (X-dist's ceiling). A checkpoint without a router gets a pass-through router.
: "${CHECKPOINT:?}" "${EVAL_DIR:?}" "${OUTPUT:?}"
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
args=()
[[ -n "${LIMIT:-}" ]] && args+=(--limit "$LIMIT")
[[ "${STATIC_CURVE:-0}" == 1 ]] && args+=(--static-curve)
python -u devtools/image_router_probe.py probe "$CHECKPOINT" "$EVAL_DIR" "$OUTPUT" "${args[@]}"
