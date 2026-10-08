#!/usr/bin/env bash
#SBATCH --job-name=caption-siglip-score
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
EVAL_SET=${EVAL_SET:?set EVAL_SET}
STAGE1_CHECKPOINT=${STAGE1_CHECKPOINT:?set STAGE1_CHECKPOINT}
OUTPUT=${OUTPUT:?set OUTPUT}
RESULT_SPECS=${RESULT_SPECS:?set RESULT_SPECS as space-separated LABEL=PATH values}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

ARGS=()
for spec in $RESULT_SPECS; do
  ARGS+=(--result "$spec")
done
python -u devtools/eval_generated_caption_siglip_retrieval.py \
  --eval-set-dir "$EVAL_SET" \
  --stage1-checkpoint "$STAGE1_CHECKPOINT" \
  --output "$OUTPUT" \
  "${ARGS[@]}"
