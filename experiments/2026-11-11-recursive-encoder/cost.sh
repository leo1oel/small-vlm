#!/usr/bin/env bash
#SBATCH --job-name=arm-l-cost
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# Measured inference cost of Arm L at K = 1, 2, 3 beside P, on one MIG slice in one job, so
# the cost ratio the Results quote is same-hardware and measured rather than estimated:
#   REPO=<checkout> devtools/submit.sh eval --time=<t> \
#     experiments/2026-11-11-recursive-encoder/cost.sh <arm-l checkpoint> <p checkpoint>
# devtools/inference_cost.py on the first 100 COCO-1000 images after 5 warm-up images, the
# same settings as experiments/2026-11-10-three-pass's cost table.
# Output: $OUT_ROOT/cost/inference-cost.json.
set -euo pipefail
ARM_L=${1:?Arm L checkpoint}
P=${2:?P checkpoint}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
OUT=${OUT_ROOT:-/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l/eval}/cost
mkdir -p "$OUT"
echo "cost $ARM_L $P commit $(git -C "$REPO" rev-parse HEAD)" > "$OUT/checkpoint-$SLURM_JOB_ID.txt"
python -u devtools/inference_cost.py \
  --arm "p=$P@two_pass" \
  --arm "k1=$ARM_L@two_pass:1" \
  --arm "k2=$ARM_L@two_pass:2" \
  --arm "k3=$ARM_L@two_pass:3" \
  --output "$OUT/inference-cost.json" --images 100
