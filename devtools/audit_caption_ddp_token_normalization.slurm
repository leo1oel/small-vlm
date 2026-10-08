#!/usr/bin/env bash
#SBATCH --job-name=caption-ddp-count-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:30:00

set -euo pipefail
: "${CHECKPOINT:?set CHECKPOINT}"
: "${EVAL_SET:?set EVAL_SET}"
: "${OUTPUT:?set OUTPUT}"
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
torchrun --standalone --nproc-per-node=2 devtools/audit_caption_ddp_token_normalization.py \
  --checkpoint "$CHECKPOINT" --eval-set-dir "$EVAL_SET" --output "$OUTPUT"
