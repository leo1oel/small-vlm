#!/usr/bin/env bash
#SBATCH --job-name=paper-heldout
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/paper-heldout-20261002-%j.log
set -euo pipefail
: "${CHECKPOINT:?}" "${EVAL_DIR:?}" "${OUTPUT:?}"
cd /gpfs/projects/krishna/jiaweigu/small-vlm
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/devtools" HF_HOME=/gpfs/scrubbed/jiawei/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
args=()
[[ -n "${LIMIT:-}" ]] && args+=(--limit "$LIMIT")
[[ "${ALLOW_UNVERIFIED_OVERLAP:-0}" == 1 ]] && args+=(--allow-unverified-overlap)
python -u devtools/paper_heldout_score.py "$CHECKPOINT" "$EVAL_DIR" "$OUTPUT" "${args[@]}"
