#!/usr/bin/env bash
# One native Merlin compatibility check. It never submits jobs or installs packages.
set -euo pipefail
umask 077

export REPO=${REPO:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-gpu-a01}
export VLM_CLUSTER=${VLM_CLUSTER:-merlin} VLM_RUNNER=${VLM_RUNNER:-seed}
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_RUNTIME_ROOT=${VLM_RUNTIME_ROOT:-/tmp/small-vlm-seed-runtime}
export VLM_VENV=${VLM_VENV:-$VLM_RUNTIME_ROOT/venvs/small-vlm}
export VLM_SMOKE_ATTEMPT=${VLM_SMOKE_ATTEMPT:-gpu-smoke-a01}
export VLM_SUBMISSION_RECEIPT=${VLM_SUBMISSION_RECEIPT:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/submission.json}
export VLM_SMOKE_DIR=${VLM_SMOKE_DIR:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/worker}
export VLM_APPROVED_COMMIT=54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1
SETUP=$REPO/experiments/2026-10-14-seed-onboarding-smoke/setup
HELPER=$SETUP/gpu_compute_smoke.py

if [[ ${1:-} == --checks ]]; then
  # The outer process owns time limits, logs and the final receipt.
  cd "$REPO"
  [[ -x "$VLM_VENV/bin/python" ]] || { echo 'missing_venv: VLM_VENV/bin/python'; exit 2; }
  [[ -n ${VLM_CUDA_HOME:-} && -x $VLM_CUDA_HOME/bin/nvcc ]] || {
    echo 'missing_cuda_toolkit: set VLM_CUDA_HOME to a prepared CUDA 13 toolkit with bin/nvcc'; exit 2;
  }
  [[ -n ${VLM_CUDA_COMPAT_DIR:-} && -r $VLM_CUDA_COMPAT_DIR/libcuda.so.1 ]] || {
    echo 'missing_cuda_compat: set VLM_CUDA_COMPAT_DIR to the prepared CUDA 13 forward-compatibility directory'; exit 2;
  }
  export CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
  export PATH=$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$VLM_VENV/bin:$PATH
  # Only the compatibility driver libraries go first. Do not shadow torch's cuDNN.
  export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PYTHONPATH=$REPO/src:$REPO/devtools${PYTHONPATH:+:$PYTHONPATH}
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
  export VLM_WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
  export TORCH_EXTENSIONS_DIR=$VLM_SMOKE_DIR/torch-extensions
  export TRITON_CACHE_DIR=$VLM_SMOKE_DIR/triton-cache
  export XDG_CACHE_HOME=$VLM_SMOKE_DIR/cache
  export TMPDIR=$VLM_SMOKE_DIR/tmp
  mkdir -p "$TMPDIR"
  # These checks protect the approved training sources and committed dependency lock.
  git diff --quiet "$VLM_APPROVED_COMMIT" HEAD -- . ':!experiments' \
    ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
  git diff --quiet HEAD -- . ':!experiments' \
    ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
  python3 "$HELPER" preflight
  echo "native-scheduler: merlin job=$VLM_JOB_ID runner=$VLM_RUNNER cluster=$VLM_CLUSTER"
  # Run upstream unmodified. Its job=local line means no Slurm allocation; the
  # native-scheduler line and immutable receipt above carry the real Merlin id.
  bash "$REPO/devtools/check_gpu.slurm"
  "$VLM_VENV/bin/python" "$HELPER" compute
  exit 0
fi

[[ $# == 0 ]] || { echo 'usage: merlin_gpu_smoke.sh [--checks]' >&2; exit 2; }
[[ $VLM_SMOKE_ATTEMPT =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'invalid attempt name' >&2; exit 2; }
mkdir -p "$(dirname "$VLM_SMOKE_DIR")"
# Refuse to overwrite an earlier worker attempt, even when the prior attempt failed.
mkdir "$VLM_SMOKE_DIR"
export VLM_SMOKE_STARTED_AT
VLM_SMOKE_STARTED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
finish() {
  local status=$?
  trap - EXIT TERM INT
  python3 "$HELPER" receipt "$status" || {
    echo 'receipt-write: failed; inspect native task logs' >&2
    ((status != 0)) || status=3
  }
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Submission returns the actual job id after the task is enqueued. Allow a short,
# bounded delay for its immutable submission receipt to reach the shared volume.
for ((i=0; i<30; i++)); do
  [[ -f "$VLM_SUBMISSION_RECEIPT" ]] && break
  sleep 1
done
export VLM_JOB_ID
VLM_JOB_ID=$(python3 "$HELPER" job-id)
python3 "$HELPER" start
# The environment is installed and archived before GPU submission. Staging is
# bounded and verifies the tar while copying it once from NAS, then extracts locally.
timeout --signal=TERM --kill-after=20s 900s python3 "$HELPER" stage
export VLM_CUDA_HOME=${VLM_CUDA_HOME:-$(python3 "$HELPER" runtime-path cuda_home)}
export VLM_CUDA_COMPAT_DIR=${VLM_CUDA_COMPAT_DIR:-$(python3 "$HELPER" runtime-path cuda_compat_dir)}
set +e
timeout --signal=TERM --kill-after=20s 600s bash "$0" --checks \
  2>&1 | tee "$VLM_SMOKE_DIR/checks.log"
statuses=("${PIPESTATUS[@]}")
set -e
status=${statuses[0]}
((status != 0 || statuses[1] == 0)) || status=${statuses[1]}
exit "$status"
