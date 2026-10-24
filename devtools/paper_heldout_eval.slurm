#!/usr/bin/env bash
#SBATCH --job-name=paper-heldout
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=02:00:00
set -euo pipefail
# Scores one checkpoint on a held-out caption set (paper_heldout_score.py):
#   CHECKPOINT=<dir> EVAL_DIR=<set, e.g. $VLM_COCO1000> OUTPUT=<json> \
#     devtools/submit.sh eval devtools/paper_heldout_eval.slurm
# LIMIT=<n> scores the first n images; ALLOW_UNVERIFIED_OVERLAP=1 as in eval_precision_control.slurm;
# SELF_DISTILL_PATH=two_pass scores a self-distilled model's two-pass path.
: "${CHECKPOINT:?}" "${EVAL_DIR:?}" "${OUTPUT:?}"
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
args=()
[[ -n "${LIMIT:-}" ]] && args+=(--limit "$LIMIT")
[[ "${ALLOW_UNVERIFIED_OVERLAP:-0}" == 1 ]] && args+=(--allow-unverified-overlap)
[[ -n "${SELF_DISTILL_PATH:-}" ]] && args+=(--self-distill-path "$SELF_DISTILL_PATH")
python -u devtools/paper_heldout_score.py "$CHECKPOINT" "$EVAL_DIR" "$OUTPUT" "${args[@]}"
