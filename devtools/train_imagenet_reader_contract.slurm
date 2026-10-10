#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/imagenet-reader-contract-20260915/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/imagenet-reader-contract-20260915/logs/%x-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/imagenet-reader-contract-20260915/fp32-math
ARM=${1:?arm required}
SEED=${2:-42}
MODE=${3:-full}
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src:$REPO/devtools"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLM_DISABLE_CUDNN_SDPA=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
OUTPUT="$ROOT/$ARM/seed-$SEED/$MODE"
EXTRA=()
case "$MODE" in
  full) ;;
  smoke|repeat) EXTRA+=(--smoke) ;;
  *) echo "invalid mode: $MODE" >&2; exit 2 ;;
esac
mkdir -p "$OUTPUT"
cp "$REPO/devtools/imagenet_reader_contract.py" "$OUTPUT/training-source.py"
"$REPO/.venv/bin/torchrun" --standalone --nproc_per_node=4 \
  "$REPO/devtools/imagenet_reader_contract.py" --arm "$ARM" --seed "$SEED" \
  --output "$OUTPUT" "${EXTRA[@]}"
if [[ "$MODE" == smoke ]]; then
  # Same three-step schedule: restore step two and reproduce step three.
  "$REPO/.venv/bin/torchrun" --standalone --nproc_per_node=4 \
    "$REPO/devtools/imagenet_reader_contract.py" --arm "$ARM" --seed "$SEED" \
    --output "$ROOT/$ARM/seed-$SEED/resume" --smoke --resume "$OUTPUT/checkpoint-2"
fi
