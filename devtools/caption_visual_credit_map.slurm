#!/usr/bin/env bash
#SBATCH --job-name=caption-credit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00

set -euo pipefail
: "${CHECKPOINT:?set CHECKPOINT}"
: "${LABEL:?set LABEL}"
: "${EVAL_SET:?set EVAL_SET}"
: "${OUTPUT:?set OUTPUT}"
NUM_SHARDS=${NUM_SHARDS:-1}
SHARD_INDEX=${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
REPO=${REPO:-$SLURM_SUBMIT_DIR}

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
mkdir -p "$(dirname "$OUTPUT")"

SCORE_ARGS=()
if [[ "${SAVE_TOKEN_SCORES:-0}" == 1 ]]; then
  SCORE_ARGS+=(--save-token-scores)
fi
python -u devtools/caption_visual_credit_map.py score \
  --checkpoint "$CHECKPOINT" \
  --label "$LABEL" \
  --eval-set-dir "$EVAL_SET" \
  --output "$OUTPUT" \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD_INDEX" "${SCORE_ARGS[@]}"
