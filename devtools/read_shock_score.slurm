#!/usr/bin/env bash
#SBATCH --job-name=read-shock-score
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=04:00:00
# Image-use scores of one checkpoint (devtools/read_shock_score.py): caption NLL with the
# real image, text-to-image attention blocked, no image, a gray image and a shuffled image,
# on a caption eval set such as the read-shock control's 256-image evalset-recap256
# (devtools/materialize_caption_eval_set.py, docs/clusters/data.md):
#   devtools/submit.sh eval devtools/read_shock_score.slurm <checkpoint> <eval dir> <output.jsonl> [scorer args...]
# SCORER names another scorer in devtools/ with the same arguments.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
CHECKPOINT=${1:?checkpoint}
EVAL_DIR=${2:?eval dir}
OUTPUT=${3:?output jsonl}
shift 3
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false VLM_DISABLE_CUDNN_SDPA=1
mkdir -p "$(dirname "$OUTPUT")"
source devtools/launcher_provenance.sh
write_provenance "$(dirname "$OUTPUT")"
python -u "devtools/${SCORER:-read_shock_score.py}" --checkpoint "$CHECKPOINT" --eval-dir "$EVAL_DIR" \
  --output "$OUTPUT" "$@"
