#!/usr/bin/env bash
#SBATCH --job-name=s1-shared-readout
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/s1-shared-readout-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/s1-shared-readout-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN_DIR=${RUN_DIR:-$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c}
STEP=${STEP:-12520}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/stage1-shared-readout-trajectory/results.json}
NUM_IMAGES=${NUM_IMAGES:-512}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "run=$RUN_DIR step=$STEP images=$NUM_IMAGES output=$OUTPUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -u devtools/stage1_shared_readout_trajectory.py "$RUN_DIR" \
  --step "$STEP" \
  --imagenet-root /gpfs/datasets/imagenet \
  --output "$OUTPUT" \
  --num-images "$NUM_IMAGES" \
  --batch-size 16 \
  --workers 8
echo "end=$(date --iso-8601=seconds)"
