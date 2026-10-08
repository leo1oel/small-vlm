#!/usr/bin/env bash
#SBATCH --job-name=armc-lexical-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --exclude=g018
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/armc-lexical-audit-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/armc-lexical-audit-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
READ_NCE=${READ_NCE:-$ROOT/caption-siglip2-naflex-arm-c-copy-read-nce-matched-1k/checkpoint-1000}
INTEGRATED=${INTEGRATED:-$ROOT/caption-siglip2-naflex-arm-c-copy-1m-continued-distill/checkpoint-1000}
EXTERNAL=${EXTERNAL:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-1000}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/lexical-mediation-read-nce-step1000/results-sublayer-v2.json}
MAX_SAMPLES=${MAX_SAMPLES:-12}
SKIP_CHECKPOINT_HASH=${SKIP_CHECKPOINT_HASH:-false}
BYPASS_TEXT_MLP_LAYER=${BYPASS_TEXT_MLP_LAYER:-}
BYPASS_LABEL=${BYPASS_LABEL:-}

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
if [[ "$SKIP_CHECKPOINT_HASH" == true ]]; then
  args+=(--skip-checkpoint-hash)
fi
if [[ -n "$BYPASS_TEXT_MLP_LAYER" || -n "$BYPASS_LABEL" ]]; then
  args+=(--bypass-text-mlp-layer "$BYPASS_TEXT_MLP_LAYER" --bypass-label "$BYPASS_LABEL")
fi

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "read_nce=$READ_NCE integrated=$INTEGRATED external=$EXTERNAL"
echo "output=$OUTPUT max_samples=$MAX_SAMPLES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -u devtools/caption_lexical_mediation_audit.py \
  --model "read_nce=$READ_NCE" \
  --model "integrated=$INTEGRATED" \
  --model "external=$EXTERNAL" \
  --head-source read_nce \
  --eval-set-dir "$EVAL_SET" \
  --output "$OUTPUT" \
  --max-samples "$MAX_SAMPLES" \
  "${args[@]}"
echo "end=$(date --iso-8601=seconds)"
