#!/usr/bin/env bash
#SBATCH --job-name=caption-msg-fit-cache
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-msg-fit-cache-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-msg-fit-cache-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
ACTIVATION_CACHE=${ACTIVATION_CACHE:?set ACTIVATION_CACHE}
OUTPUT=${OUTPUT:?set OUTPUT}
ARCHITECTURE=${ARCHITECTURE:?set ARCHITECTURE}
RANKS=${RANKS:-32}
STEPS=${STEPS:-1000}
BATCH_IMAGES=${BATCH_IMAGES:-8}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
python -u devtools/caption_message_conditioned_fit_cache.py \
  --activation-cache "$ACTIVATION_CACHE" \
  --output "$OUTPUT" \
  --architecture "$ARCHITECTURE" \
  --ranks $RANKS \
  --steps "$STEPS" \
  --batch-images "$BATCH_IMAGES" \
  --learning-rate 0.001 \
  --null-weight 10
echo "end=$(date --iso-8601=seconds)"
