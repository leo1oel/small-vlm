#!/usr/bin/env bash
set -euo pipefail
umask 077
export VLM_CLUSTER=merlin VLM_RUNNER=seed PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export VLM_RUNTIME_ROOT=/tmp/small-vlm-seed-runtime VLM_VENV=/tmp/small-vlm-seed-runtime/venvs/small-vlm
export VLM_CUDA_HOME=$VLM_RUNTIME_ROOT/cuda13/usr/local/cuda-13.0
export VLM_CUDA_COMPAT_DIR=$VLM_CUDA_HOME/compat CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
export PATH=$VLM_VENV/bin:$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$REPO/src:$REPO/devtools HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLM_WANDB_MODE=disabled WANDB_MODE=disabled
cd "$REPO"
exec /usr/bin/python3 "$REPO/experiments/2026-10-14-p1a-n2-cross-wiring/setup/native_formal_eval_a01.py"
