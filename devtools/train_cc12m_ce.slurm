#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/cc12m-ce-20260916/logs/%x-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/cc12m-ce-20260916
ARM=${1:?dense|visual-expert}
MODE=${2:?audit|smoke|full}
case "$ARM" in
  dense) CONFIG=exp-native-cc12m-ce-full ;;
  visual-expert) CONFIG=exp-native-cc12m-visual-expert-ce-full ;;
  *) exit 2 ;;
esac
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
unset DELTA_TUNING VLM_PRETRAIN_CKPT
export WANDB_MODE=offline WANDB_DIR="$ROOT/wandb"
export WANDB_PROJECT=small-vlm WANDB_RUN_GROUP=cc12m-ce-20260916
mkdir -p "$ROOT/wandb"
if [[ "$MODE" == audit ]]; then
  .venv/bin/python devtools/audit_cc12m_ce.py
  exit
fi
if [[ "$MODE" == release-check ]]; then
  .venv/bin/python devtools/audit_cc12m_ce.py --checkpoint-arm "$ARM" --fresh-run-only
  exit
fi
run() {
  local mode=$1
  shift
  local output="$ROOT/$ARM/$mode"
  mkdir -p "$output"
  .venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
    -cn "$CONFIG" "trainer.output_dir=$output" "trainer.run_name=cc12m-$ARM-$mode" \
    "hydra.run.dir=$output/hydra" "$@"
}
case "$MODE" in
  resume-recheck)
    # Independent replay of the identical saved state, preserving both original
    # smoke outputs. Distinguishes repeatability from continuous/resumed drift.
    test ! -d "$ROOT/$ARM/resume-recheck"
    run resume-recheck "dataset.wds_path=$ROOT/smoke-dataset" trainer.max_steps=4 trainer.warmup_steps=0 'trainer.milestone_save_steps=[4]' trainer.report_to=none \
      "trainer.resume_from_checkpoint=$ROOT/$ARM/smoke/checkpoint-2"
    ;;
  smoke)
    test -f "$ROOT/initial-audit.json"
    run smoke "dataset.wds_path=$ROOT/smoke-dataset" trainer.max_steps=4 trainer.warmup_steps=0 'trainer.milestone_save_steps=[2,4]' trainer.report_to=none
    run resume-smoke "dataset.wds_path=$ROOT/smoke-dataset" trainer.max_steps=4 trainer.warmup_steps=0 'trainer.milestone_save_steps=[4]' trainer.report_to=none \
      "trainer.resume_from_checkpoint=$ROOT/$ARM/smoke/checkpoint-2"
    .venv/bin/python devtools/audit_cc12m_ce.py --checkpoint-arm "$ARM"
    ;;
  full)
    test -f "$ROOT/dense/smoke-audit.json"
    test -f "$ROOT/visual-expert/smoke-audit.json"
    run full
    ;;
  *) exit 2 ;;
esac
