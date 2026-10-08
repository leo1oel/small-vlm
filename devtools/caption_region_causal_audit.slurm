#!/usr/bin/env bash
#SBATCH --job-name=caption-region-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
set -euo pipefail
: "${MANIFEST:?}" "${CHECKPOINTS:?LABEL=PATH entries}" "${OUT:?}"
REPO=${SLURM_SUBMIT_DIR:?submit from repository root}
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$REPO/src:$REPO/devtools"
args=(); for ck in $CHECKPOINTS; do args+=(--checkpoint "$ck"); done
python -u devtools/caption_region_causal_audit.py \
  --manifest "$MANIFEST" --output "$OUT" "${args[@]}"
