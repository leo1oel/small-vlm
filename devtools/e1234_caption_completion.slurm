#!/usr/bin/env bash
#SBATCH --job-name=e1234-caption
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/e1234-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/e1234-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/e1234-completion-20260923
CASE=${CASE:?set CASE}
case "$CASE" in
  e1-lambda01) CONFIG=exp-e1-joint-attention-matched; WEIGHT=0.1 ;;
  e1-lambda1) CONFIG=exp-e1-joint-attention-matched; WEIGHT=1.0 ;;
  e1-lambda10) CONFIG=exp-e1-joint-attention-matched; WEIGHT=10.0 ;;
  e3-ce) CONFIG=exp-e3-direct-attention-matched; WEIGHT=0.0 ;;
  e4-ce) CONFIG=exp-e4-attention-ce-matched; WEIGHT=0.0 ;;
  e4-retention) CONFIG=exp-e1234-caption-matched; WEIGHT=1.0 ;;
  e2-full-trunk) CONFIG=exp-e2-full-trunk-caption-matched; WEIGHT=1.0 ;;
  *) echo "unknown CASE=$CASE" >&2; exit 2 ;;
esac
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false WANDB_MODE=offline
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT="$ROOT/$CASE"
extra=()
if [[ "${SMOKE:-0}" == 1 ]]; then
  OUT="$ROOT/smoke/$CASE-$SLURM_JOB_ID"
  extra+=(trainer.max_steps=3 trainer.save_steps=3 trainer.milestone_save_steps='[3]')
  unset VLM_SEGMENT_STEPS
else
  # Keep max_steps=221020 throughout; each chained job continues exact state.
  export VLM_SEGMENT_STEPS=40000
fi
mkdir -p "$OUT"
torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" trainer.visual_distill_weight="$WEIGHT" \
  trainer.output_dir="$OUT" trainer.run_name="$CASE" hydra.run.dir="$OUT/hydra" "${extra[@]}"
