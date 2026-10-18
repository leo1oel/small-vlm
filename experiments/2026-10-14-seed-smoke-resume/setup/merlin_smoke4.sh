#!/usr/bin/env bash
# Native Smoke 4. Preparation and the original launcher only; no submission/retry.
set -euo pipefail
umask 077
export VLM_CLUSTER=merlin VLM_RUNNER=seed
export VLM_EXPERIMENT=2026-10-14-seed-smoke-resume
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_RUNTIME_ROOT=/tmp/small-vlm-seed-runtime
export VLM_VENV=$VLM_RUNTIME_ROOT/venvs/small-vlm
export VLM_RUNTIME_ARCHIVE=$VLM_SCRATCH/runtime/smoke1-54d535b-runtime.tar
export VLM_RUNTIME_SHA256=b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180
export VLM_RECAP_WDS=/tmp/small-vlm-seed-data/encoder-recap-clean-v1
export VLM_NAS_RECAP=$VLM_SCRATCH/datasets/encoder-recap-clean-v1
export VLM_DATA_RECEIPT=$VLM_NAS_RECAP/download-completion.json
export VLM_CUDA_HOME=$VLM_RUNTIME_ROOT/cuda13/usr/local/cuda-13.0
export VLM_CUDA_COMPAT_DIR=$VLM_CUDA_HOME/compat
export CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
export PATH=$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$VLM_VENV/bin:$PATH
export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$REPO/src:$REPO/devtools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export VLM_WANDB_MODE=online WANDB_MODE=online HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NPROC=4 AUTO_REQUEUE=0
unset VLM_SEGMENT_END_STEP VLM_TORCHRUN_DRY
export VLM_OP=$VLM_SCRATCH/runtime/op-2.41.0
export VLM_OP_TOKEN_FILE=$VLM_SCRATCH/private/runners-token
source "$REPO/devtools/cluster_env.sh"
if [[ ${1:-} == --train ]]; then
  [[ $# == 1 && ( $VLM_ORIGINAL_MODE == full || $VLM_ORIGINAL_MODE == resume-check ) ]]
  vlm_load_secrets WANDB_API_KEY >/dev/null 2>&1 || { echo 'required training secret unavailable'; exit 2; }
  export _VLM_SECRETS_LOADED
  exec bash "$REPO/devtools/train_precision_control.slurm" control fp32 "$VLM_ORIGINAL_MODE"
fi
[[ $# == 0 ]]
exec /usr/bin/python3 "$REPO/experiments/$VLM_EXPERIMENT/setup/native_smoke4.py"
