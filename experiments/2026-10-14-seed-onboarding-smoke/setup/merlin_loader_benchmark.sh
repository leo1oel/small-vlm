#!/usr/bin/env bash
# Native CPU setup benchmark only; no submission, installation, training or retries.
set -euo pipefail
umask 077
export REPO=${REPO:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-loader-a01}
export VLM_CLUSTER=merlin VLM_RUNNER=seed
export VLM_APPROVED_COMMIT=54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_RUNTIME_ROOT=${VLM_RUNTIME_ROOT:-/tmp/small-vlm-seed-runtime}
export VLM_VENV=${VLM_VENV:-$VLM_RUNTIME_ROOT/venvs/small-vlm}
export VLM_SMOKE_ATTEMPT=${VLM_SMOKE_ATTEMPT:-loader-a01}
export VLM_SMOKE_DIR=$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/worker
export VLM_SUBMISSION_RECEIPT=${VLM_SUBMISSION_RECEIPT:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/submission.json}
export VLM_EGRESS_COMPLETION=${VLM_EGRESS_COMPLETION:-$VLM_SCRATCH/setup/egress-a01/worker/completion.json}
export VLM_OP=${VLM_OP:-$VLM_SCRATCH/runtime/op-2.41.0}
export VLM_OP_TOKEN_FILE=${VLM_OP_TOKEN_FILE:-$VLM_SCRATCH/private/runners-token}
export VLM_RECAP_WDS=yiming/encoder-recap-clean-v1
export RANKS=1 WORLD_SIZE=4 DURATION=600 WARMUP=240
export CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
SETUP=$REPO/experiments/2026-10-14-seed-onboarding-smoke/setup
HELPER=$SETUP/loader_benchmark_receipt.py
RUNTIME_HELPER=$SETUP/gpu_compute_smoke.py

if [[ ${1:-} == --original ]]; then
  source "$REPO/devtools/cluster_env.sh"
  # Secret values stay in this child environment. The logger also redacts signed URLs.
  vlm_load_secrets AZURE_SAS_TOKEN >/dev/null 2>&1 || {
    echo 'secret-load failed: AZURE_SAS_TOKEN is required'; exit 2;
  }
  export _VLM_SECRETS_LOADED
  exec bash "$REPO/devtools/benchmark_data_loader.slurm"
fi

[[ $# == 0 && $VLM_SMOKE_ATTEMPT =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p "$(dirname "$VLM_SMOKE_DIR")"
mkdir "$VLM_SMOKE_DIR"  # Fresh attempt only; never overwrite evidence.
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
export VLM_JOB_ID VLM_MERLIN_JOB_ID
VLM_JOB_ID=$(python3 "$HELPER" job-id)
VLM_MERLIN_JOB_ID=$VLM_JOB_ID
# No fabricated Slurm allocation or job identity. The unmodified launcher prints
# job=local; start/completion receipts carry the actual native Merlin job id.
export MSC_CACHE_DIR=$VLM_SCRATCH/msc-cache/job-$VLM_JOB_ID
export MSC_CONFIG=$REPO/src/vlm/data/msc_config_wds.yaml
cd "$REPO"
git diff --quiet "$VLM_APPROVED_COMMIT" HEAD -- . ':!experiments' \
  ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
git diff --quiet HEAD -- . ':!experiments' \
  ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
unexpected=$(git ls-files --others --exclude-standard -- . ':!experiments' \
  ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md')
[[ -z "$unexpected" ]] || { echo 'untracked core files: refusing launch'; exit 2; }
python3 "$HELPER" gate
timeout --signal=TERM --kill-after=20s 900s python3 "$RUNTIME_HELPER" stage \
  >"$VLM_SMOKE_DIR/runtime-stage.log" 2>&1
export CUDA_HOME
CUDA_HOME=$(python3 "$RUNTIME_HELPER" runtime-path cuda_home)
export PATH="$VLM_VENV/bin:$VLM_RUNTIME_ROOT/bin:$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME=$VLM_SCRATCH/cache/loader-$VLM_JOB_ID
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$REPO/devtools/cluster_env.sh"
python3 "$HELPER" start
# The Python supervisor runs the original launcher under its original 30-minute
# deadline, captures JSON measurements, and rejects missing/failed rank results.
python3 "$HELPER" benchmark
