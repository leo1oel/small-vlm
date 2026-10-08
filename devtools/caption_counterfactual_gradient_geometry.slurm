#!/usr/bin/env bash
#SBATCH --job-name=caption-cf-grad
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-cf-grad-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/caption-cf-grad-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
MODEL_SPECS=${MODEL_SPECS:-"external1000=$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-1000 integrated1000=$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-1000"}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/counterfactual-gradient-geometry/results.json}
MAX_SAMPLES=${MAX_SAMPLES:-12}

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

args=()
for spec in $MODEL_SPECS; do
  args+=(--model "$spec")
done

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "models=$MODEL_SPECS"
echo "output=$OUTPUT max_samples=$MAX_SAMPLES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -u devtools/caption_counterfactual_gradient_geometry.py \
  "${args[@]}" \
  --eval-set-dir "$EVAL_SET" \
  --output "$OUTPUT" \
  --max-samples "$MAX_SAMPLES"
echo "end=$(date --iso-8601=seconds)"
