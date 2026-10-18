#!/usr/bin/env bash
# Native allocation; no submission, dependency installation, or automatic retry.
set -euo pipefail
umask 077
export VLM_CLUSTER=merlin VLM_RUNNER=seed
export VLM_EXPERIMENT=2026-10-14-seed-smoke-numerics-parity
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_RUNTIME_ROOT=${VLM_RUNTIME_ROOT:-/tmp/small-vlm-seed-runtime}
export VLM_VENV=$VLM_RUNTIME_ROOT/venvs/small-vlm
export VLM_RECAP_WDS=/tmp/small-vlm-seed-data/encoder-recap-clean-v1
export VLM_NAS_RECAP=$VLM_SCRATCH/datasets/encoder-recap-clean-v1
export VLM_DATA_RECEIPT=$VLM_NAS_RECAP/download-completion.json
export VLM_CUDA_HOME=$VLM_RUNTIME_ROOT/cuda13/usr/local/cuda-13.0
export VLM_CUDA_COMPAT_DIR=$VLM_CUDA_HOME/compat
export CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
export PATH=$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$VLM_VENV/bin:$PATH
export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$REPO/src:$REPO/devtools PYTHONDONTWRITEBYTECODE=1
export VLM_WANDB_MODE=online WANDB_MODE=online HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export KEEP_CKPT=1 PRECISION=fp32 RESUME=0 AUTO_REQUEUE=0
export CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
export VLM_OP=${VLM_OP:-$VLM_SCRATCH/runtime/op-2.41.0}
export VLM_OP_TOKEN_FILE=${VLM_OP_TOKEN_FILE:-$VLM_SCRATCH/private/runners-token}
source "$REPO/devtools/cluster_env.sh"
if [[ ${1:-} == --train ]]; then
  [[ $# == 3 && ( $2 == replay-smoke && $3 == 4 || $2 == replay && $3 == 300 ) ]]
  export VLM_ARM=$2
  vlm_load_secrets WANDB_API_KEY
  exec bash "$REPO/devtools/benchmark_training_throughput.slurm" "$2" "$3"
fi
[[ $# == 0 ]]
exec /usr/bin/python3 "$REPO/experiments/$VLM_EXPERIMENT/setup/native_smoke2.py"
