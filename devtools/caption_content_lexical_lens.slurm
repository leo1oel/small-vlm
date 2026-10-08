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
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -u devtools/caption_content_lexical_lens.py \
  --model "native=$NATIVE" --model "external=$EXTERNAL" \
  --model "strict-native=$STRICT_NATIVE" --eval-set-dir "$EVAL_SET" \
  --target-manifest "$TARGET_MANIFEST" --output "$OUTPUT"
