#!/usr/bin/env bash
# Runbook step 10 only. Native worker wrapper; never submit, install or resume.
set -euo pipefail
umask 077
export VLM_FOUR_IMAGE_KIND=${1:?usage: merlin_four_image.sh eval|judge [--original]}
[[ "$VLM_FOUR_IMAGE_KIND" == eval || "$VLM_FOUR_IMAGE_KIND" == judge ]] || exit 2
export REPO=${REPO:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-four-image-$VLM_FOUR_IMAGE_KIND-a02}
export VLM_CLUSTER=merlin VLM_RUNNER=seed
export VLM_APPROVED_COMMIT=54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_RUNTIME_ROOT=${VLM_RUNTIME_ROOT:-/tmp/small-vlm-seed-runtime}
export VLM_VENV=${VLM_VENV:-$VLM_RUNTIME_ROOT/venvs/small-vlm}
export VLM_SMOKE_ATTEMPT=${VLM_SMOKE_ATTEMPT:-four-image-$VLM_FOUR_IMAGE_KIND-a02}
export VLM_SMOKE_DIR=$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/worker
export VLM_SUBMISSION_RECEIPT=${VLM_SUBMISSION_RECEIPT:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/submission.json}
export VLM_TRAIN_PRECHECK_COMPLETION=${VLM_TRAIN_PRECHECK_COMPLETION:-$VLM_SCRATCH/setup/train-precheck-local-a02/worker/completion.json}
export VLM_FOUR_IMAGE_EVAL_COMPLETION=${VLM_FOUR_IMAGE_EVAL_COMPLETION:-$VLM_SCRATCH/setup/four-image-eval-a02/worker/completion.json}
export VLM_OP=${VLM_OP:-$VLM_SCRATCH/runtime/op-2.41.0}
export VLM_OP_TOKEN_FILE=${VLM_OP_TOKEN_FILE:-$VLM_SCRATCH/private/runners-token}
export LIMIT=4 MAX_NEW_TOKENS=1024 WORKERS=8
export MODEL_NAME=2026-10-14-seed-onboarding-smoke-smoke-a02
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
SETUP=$REPO/experiments/2026-10-14-seed-onboarding-smoke/setup
HELPER=$SETUP/four_image_receipt.py
source "$REPO/devtools/cluster_env.sh"
export SMOKE_ROOT=$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-smoke-a02
export CHECKPOINT=$SMOKE_ROOT/control/fp32/smoke/checkpoint-4
export EVAL_OUTPUT=$SMOKE_ROOT/eval CAPTIONS=$SMOKE_ROOT/eval/capeval-captions.json
export OUTPUT_DIR=$EVAL_OUTPUT
[[ "$VLM_FOUR_IMAGE_KIND" == eval ]] || export OUTPUT_DIR=$EVAL_OUTPUT/judge CUDA_VISIBLE_DEVICES=''

if [[ ${2:-} == --original ]]; then
  if [[ "$VLM_FOUR_IMAGE_KIND" == eval ]]; then
    "$VLM_VENV/bin/python" - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("four-image eval requires exactly one visible CUDA device")
print("four-image-cuda: one visible device", flush=True)
PY
    exec bash "$REPO/devtools/eval_precision_control.slurm" "$CHECKPOINT" "$OUTPUT_DIR"
  fi
  # Only this child resolves secrets. Neither their values nor op stderr is logged.
  vlm_load_secrets AZURE_OPENAI_ENDPOINT AZURE_OPENAI_API_KEY AZURE_OPENAI_DEPLOYMENT AZURE_OPENAI_API_VERSION >/dev/null 2>&1 || {
    echo 'four-image-secret-load: failed'; exit 2;
  }
  export _VLM_SECRETS_LOADED
  exec bash "$REPO/devtools/eval_capeval_judge.slurm"
fi
[[ $# == 1 && $VLM_SMOKE_ATTEMPT =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p "$(dirname "$VLM_SMOKE_DIR")"
mkdir "$VLM_SMOKE_DIR"
export VLM_SMOKE_STARTED_AT
VLM_SMOKE_STARTED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
finish() {
  local code=$?
  trap - EXIT TERM INT
  python3 "$HELPER" receipt "$code" || { ((code != 0)) || code=3; }
  exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for ((i=0; i<30; i++)); do
  [[ -f "$VLM_SUBMISSION_RECEIPT" ]] && break
  sleep 1
done
export VLM_JOB_ID VLM_MERLIN_JOB_ID SLURM_JOB_ID
VLM_JOB_ID=$(python3 "$HELPER" job-id)
VLM_MERLIN_JOB_ID=$VLM_JOB_ID
SLURM_JOB_ID=$VLM_JOB_ID  # Actual native id; original judge/provenance requires this alias.
export MSC_CACHE_DIR=$VLM_SCRATCH/msc-cache/job-$VLM_JOB_ID
# Keep compiled libraries and temporary files off NAS, isolated by actual job and attempt.
export VLM_LOCAL_JOB_ROOT=/tmp/small-vlm-seed-jobs/$VLM_JOB_ID/$VLM_SMOKE_ATTEMPT
export TORCH_EXTENSIONS_DIR=$VLM_LOCAL_JOB_ROOT/torch-extensions
export TRITON_CACHE_DIR=$VLM_LOCAL_JOB_ROOT/triton-cache
export TORCHINDUCTOR_CACHE_DIR=$VLM_LOCAL_JOB_ROOT/inductor-cache
export XDG_CACHE_HOME=$VLM_LOCAL_JOB_ROOT/cache
export TMPDIR=$VLM_LOCAL_JOB_ROOT/tmp
export TMP=$TMPDIR TEMP=$TMPDIR
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
cd "$REPO"
git diff --quiet "$VLM_APPROVED_COMMIT" HEAD -- . ':!experiments' ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
git diff --quiet HEAD -- . ':!experiments' ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
unexpected=$(git ls-files --others --exclude-standard -- . ':!experiments' ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md')
[[ -z "$unexpected" ]] || { echo 'untracked core files: refusing launch'; exit 2; }
python3 "$HELPER" start
python3 "$HELPER" gate
timeout --signal=TERM --kill-after=20s 900s python3 "$SETUP/gpu_compute_smoke.py" stage \
  >"$VLM_SMOKE_DIR/runtime-stage.log" 2>&1
export CUDA_HOME
CUDA_HOME=$(python3 "$SETUP/gpu_compute_smoke.py" runtime-path cuda_home)
export PATH=$VLM_RUNTIME_ROOT/bin:$CUDA_HOME/bin:$VLM_VENV/bin:$PATH
if [[ "$VLM_FOUR_IMAGE_KIND" == eval ]]; then
  export VLM_CUDA_COMPAT_DIR=${VLM_CUDA_COMPAT_DIR:-$(python3 "$SETUP/gpu_compute_smoke.py" runtime-path cuda_compat_dir)}
  export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
export PYTHONPATH=$REPO/src:$REPO/devtools HF_HOME=$VLM_HF_HOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
mkdir "$OUTPUT_DIR"  # Refuse to resume or mix any previous output.
python3 "$HELPER" run
python3 "$HELPER" result
