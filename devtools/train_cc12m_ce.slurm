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
source "$REPO/devtools/cluster_env.sh"
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/cc12m-ce-20260916
ARM=${1:?dense|visual-expert}
MODE=${2:?audit|smoke|full}
case "$ARM" in
  dense) CONFIG=exp-native-cc12m-ce-full ;;
  visual-expert) CONFIG=exp-native-cc12m-visual-expert-ce-full ;;
  *) exit 2 ;;
esac
cd "$REPO"
vlm_load_modules
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
unset DELTA_TUNING VLM_PRETRAIN_CKPT
if [[ "$MODE" == audit ]]; then
  .venv/bin/python devtools/audit_cc12m_ce.py
  exit
fi
if [[ "$MODE" == release-check ]]; then
  .venv/bin/python devtools/audit_cc12m_ce.py --checkpoint-arm "$ARM" --fresh-run-only
  exit
fi
# A subshell per invocation, so each mode gets its own W&B name and run id.
run() (
  mode=$1
  shift
  output="$ROOT/$ARM/$mode"
  mkdir -p "$output"
  vlm_wandb_env "$ROOT/wandb" "cc12m-$ARM-$mode" cc12m-ce-20260916
  .venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
    -cn "$CONFIG" "trainer.output_dir=$output" "trainer.run_name=$WANDB_NAME" \
    "hydra.run.dir=$output/hydra" "$@"
)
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
