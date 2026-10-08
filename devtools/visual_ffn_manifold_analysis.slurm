#!/usr/bin/env bash
#SBATCH --job-name=vffn-manifold
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/vffn-manifold-%A-%a.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/vffn-manifold-%A-%a.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUNS=(
  "$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy"
  "$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-write-before-read"
)
LABELS=(attention-before-ffn write-before-read)

run=${RUNS[$SLURM_ARRAY_TASK_ID]}
label=${LABELS[$SLURM_ARRAY_TASK_ID]}
output="$ROOT/caption-interface-analysis/visual-ffn-manifold/$label/results.json"
if [[ -s "$output" ]]; then
  echo "refusing to overwrite completed result: $output" >&2
  exit 2
fi

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u devtools/visual_ffn_manifold_analysis.py "$run" \
  --step 12520 \
  --imagenet-root /gpfs/datasets/imagenet \
  --output "$output" \
  --num-images 512 \
  --batch-size 16 \
  --workers 8 \
  --samples-per-image 4
