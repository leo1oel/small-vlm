#!/usr/bin/env bash
#SBATCH --job-name=caption-content-lens
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00

set -euo pipefail
: "${NATIVE:?set NATIVE checkpoint}"
: "${EXTERNAL:?set EXTERNAL checkpoint}"
: "${STRICT_NATIVE:?set STRICT_NATIVE checkpoint}"
: "${EVAL_SET:?set EVAL_SET functionality-set directory}"
: "${TARGET_MANIFEST:?set TARGET_MANIFEST manually verified visual targets}"
: "${OUTPUT:?set OUTPUT json path}"
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
vlm_load_modules
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -u devtools/caption_content_lexical_lens.py \
  --model "native=$NATIVE" --model "external=$EXTERNAL" \
  --model "strict-native=$STRICT_NATIVE" --eval-set-dir "$EVAL_SET" \
  --target-manifest "$TARGET_MANIFEST" --output "$OUTPUT"
