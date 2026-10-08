#!/usr/bin/env bash
#SBATCH --job-name=qk-spectrum-causal
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/qk-spectrum-causal-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/qk-spectrum-causal-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
NATIVE=${NATIVE:-$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667}
EXTERNAL=${EXTERNAL:-$ROOT/caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667}
TARGET=${TARGET:-$NATIVE}
ATTENTION_SET=${ATTENTION_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
CAPTION_SET=${CAPTION_SET:-$ROOT/caption-interface-analysis/coco-karpathy-test-128-seed20260818}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/qk-spectral-causal-paper-fixed-20260826}
ATTENTION_SAMPLES=${ATTENTION_SAMPLES:-12}
CAPTION_SAMPLES=${CAPTION_SAMPLES:-128}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-96}
VARIANTS=${VARIANTS:-"baseline qk_top3 qk_random3 sym_top3 sym_bottom3 antisym_top6"}
STAGE1_CHECKPOINT=${STAGE1_CHECKPOINT:-$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-layerwise-w02-fixed/checkpoint-12520}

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
export WANDB_MODE=disabled

mkdir -p "$OUTPUT" "$ROOT/logs"
echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
echo "native=$NATIVE"
echo "external=$EXTERNAL"
echo "target=$TARGET"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

SPECTRUM_ARGS=(
  --spectrum-model "native=$NATIVE"
  --spectrum-model "external=$EXTERNAL"
)
if [[ -n "${REVERSE_CHECKPOINT:-}" ]]; then
  SPECTRUM_ARGS+=(--spectrum-model "reverse=$REVERSE_CHECKPOINT")
fi
read -r -a variant_names <<< "$VARIANTS"
VARIANT_ARGS=()
RESULT_ARGS=()
for variant in "${variant_names[@]}"; do
  VARIANT_ARGS+=(--variant "$variant")
  RESULT_ARGS+=(--result "$variant=$OUTPUT/$variant/results.json")
done

python -u devtools/caption_qk_spectral_causal.py \
  "${SPECTRUM_ARGS[@]}" \
  "${VARIANT_ARGS[@]}" \
  --target-checkpoint "$TARGET" \
  --attention-eval-set "$ATTENTION_SET" \
  --caption-eval-set "$CAPTION_SET" \
  --output-dir "$OUTPUT" \
  --attention-samples "$ATTENTION_SAMPLES" \
  --caption-samples "$CAPTION_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS"

python -u devtools/eval_generated_caption_siglip_retrieval.py \
  --eval-set-dir "$CAPTION_SET" \
  --stage1-checkpoint "$STAGE1_CHECKPOINT" \
  "${RESULT_ARGS[@]}" \
  --output "$OUTPUT/siglip2-retrieval.json"

echo "end=$(date --iso-8601=seconds)"
