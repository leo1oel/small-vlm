#!/usr/bin/env bash
# Native hardware preflight only; no installation, training, or submission.
set -euo pipefail
umask 077
export VLM_CLUSTER=merlin VLM_RUNNER=seed
export VLM_RUNTIME_ROOT=/tmp/small-vlm-seed-runtime
export VLM_VENV=$VLM_RUNTIME_ROOT/venvs/small-vlm
export VLM_CUDA_HOME=$VLM_RUNTIME_ROOT/cuda13/usr/local/cuda-13.0
export VLM_CUDA_COMPAT_DIR=$VLM_CUDA_HOME/compat
export CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
export PATH=$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$VLM_VENV/bin:$PATH
export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$REPO/src:$REPO/devtools PYTHONDONTWRITEBYTECODE=1
source "$REPO/devtools/cluster_env.sh"
exec /usr/bin/python3 "$REPO/experiments/2026-10-14-seed-smoke-multinode-zero2/setup/native_preflight.py"
