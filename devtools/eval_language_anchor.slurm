#!/usr/bin/env bash
#SBATCH --job-name=anchor-eval
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/language-anchor-eval-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/language-anchor-eval-%j.out

set -euo pipefail
: "${CKPT:?Set CKPT to a VLM checkpoint or saved model directory}"
: "${OUT:?Set OUT to the destination results.json}"

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
EVAL_SET_DIR="${EVAL_SET_DIR:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}"
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
set -a
source .env
set +a
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u devtools/eval_language_anchor.py "$CKPT" \
  --eval-set-dir "$EVAL_SET_DIR" \
  --output "$OUT"
