#!/usr/bin/env bash
#SBATCH --job-name=eval-read-map-gen
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CHECKPOINT=${CHECKPOINT:-$ROOT/caption-siglip2-naflex-arm-c-1m-continued-distill/checkpoint-22667}
EVAL_SET=${EVAL_SET:-/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set}
OUTPUT=${OUTPUT:-$ROOT/caption-interface-analysis/trained-shared-read-map-generation}
MAX_SAMPLES=${MAX_SAMPLES:-12}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-96}
if [[ -n "${MAP_SPECS:-}" ]]; then
  IFS=';' read -r -a map_specs <<<"$MAP_SPECS"
else
  map_specs=(
    "linear-kv:$ROOT/caption-interface-analysis/trained-shared-read-map-linear-kv/map-step-500.pt:kv"
    "orthogonal-kv:$ROOT/caption-interface-analysis/trained-shared-read-map-orthogonal-kv/map-step-500.pt:kv"
    "linear-v:$ROOT/caption-interface-analysis/trained-shared-read-map-linear-v/map-step-500.pt:v"
  )
fi
map_args=()
for spec in "${map_specs[@]}"; do
  map_args+=(--map "$spec")
done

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
export WANDB_MODE=disabled
mkdir -p "$OUTPUT" /gpfs/scrubbed/jiawei/vision-transplant-caption/eval

echo "node=$(hostname) job=${SLURM_JOB_ID} start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u devtools/eval_caption_shared_read_map_generation.py \
  --checkpoint "$CHECKPOINT" \
  --eval-set-dir "$EVAL_SET" \
  --output-dir "$OUTPUT" \
  --max-samples "$MAX_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  "${map_args[@]}"

echo "end=$(date --iso-8601=seconds)"
