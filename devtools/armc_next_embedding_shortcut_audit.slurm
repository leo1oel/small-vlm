#!/usr/bin/env bash
#SBATCH --job-name=armc-nep-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/armc-nep-audit-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/armc-nep-audit-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
RUN=/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-causal-next-position
OUTPUT=/gpfs/scrubbed/jiawei/vision-distill-stage1/armc-next-embedding-shortcut-audit/results.json

if [[ -e "${OUTPUT}" ]]; then
  echo "refusing to overwrite existing result: ${OUTPUT}" >&2
  exit 2
fi

cd "${REPO}"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="${REPO}/src:${REPO}"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u devtools/armc_next_embedding_shortcut_audit.py "${RUN}" \
  --step 12520 \
  --imagenet-root /gpfs/datasets/imagenet \
  --output "${OUTPUT}" \
  --num-images 512 \
  --batch-size 8 \
  --workers 8 \
  --prefix-chunk-size 8 \
  --temperature 0.07 \
  --bootstrap-samples 100000
