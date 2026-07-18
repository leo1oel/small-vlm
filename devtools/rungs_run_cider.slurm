#!/bin/bash
# ============================================================================
# eval gate rung: COCO Karpathy-test CIDEr — concise-prompt generation +
# CIDEr scoring. Separate from rungs_run_captions.slurm's "detailed" pass
# (used for CLIPScore): CIDEr needs COCO-length captions, see
# rungs_generate_captions.py's module docstring for why. CKPT / ARM /
# MANIFEST required. Scavenger (ckpt-all).
#
# Runtime dependency: checkpoints serializing cross_modal_mask_mode=
# bidir_image (e.g. the stdmse lineage) need that mode's implementation on
# `main` (ships separately in PR #37, src/vlm/models/xmodal_mask.py +
# modeling_vlm.py) — without it, generation on those checkpoints either
# raises (generate(): ValueError, unknown cross_modal_mask mode) or silently
# runs plain causal attention (bare forward(labels=None)), neither of which
# is the checkpoint's trained behavior.
# ============================================================================
#SBATCH --job-name=rungs-cider
#SBATCH --partition=ckpt-all
#SBATCH --account=cse-ckpt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --output=/mmfs1/gscratch/krishna/leoym/small-vlm/logs/rungs_cider_%j.log
#SBATCH --error=/mmfs1/gscratch/krishna/leoym/small-vlm/logs/rungs_cider_%j.log

set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    REPO="${REPO:-$SLURM_SUBMIT_DIR}"
else
    REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
fi
cd "$REPO"

VENV_PY=/gscratch/scrubbed/leoym/venvs/s2-harness-p9/bin/python
[ -x "$VENV_PY" ]

type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load cuda/12.9.1
export DS_SKIP_CUDA_CHECK=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE=/gscratch/krishna/leoym/hf_cache/datasets
export PYTHONPATH="${REPO}/src"
export PATH="/mmfs1/sw/openjdk/23.0.1/bin:${PATH}"

CKPT="${CKPT:?set CKPT}"
ARM="${ARM:?set ARM}"
STEP="$(basename "${CKPT}" | sed 's/checkpoint-//')"
MANIFEST="${MANIFEST:?set MANIFEST}"
OUT_DIR="${OUT_DIR:-/mmfs1/gscratch/krishna/leoym/small-vlm/logs/eval_rungs/captions}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
LIMIT="${LIMIT:-0}"

mkdir -p "$OUT_DIR"
CAPTIONS_OUT="${OUT_DIR}/${ARM}__checkpoint-${STEP}_captions_concise.json"
CIDER_OUT="${OUT_DIR}/${ARM}__checkpoint-${STEP}_cider.json"

echo "[rungs-cider] node=$(hostname) arm=${ARM} step=${STEP} ckpt=${CKPT}"

"$VENV_PY" devtools/rungs_generate_captions.py \
    --ckpt "${CKPT}" --arm "${ARM}" --manifest "${MANIFEST}" \
    --out-captions "${CAPTIONS_OUT}" --max-new-tokens "${MAX_NEW_TOKENS}" \
    --query-mode concise --limit "${LIMIT}"

"$VENV_PY" devtools/rungs_cider.py \
    --captions "${CAPTIONS_OUT}" --out "${CIDER_OUT}"

echo "END TIME: $(date)"
