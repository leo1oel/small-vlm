#!/usr/bin/env bash
# Prepare-only source: invoked by one native Merlin job; never submits or installs.
set -euo pipefail
umask 077
export REPO=${REPO:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-egress-a01}
export VLM_CLUSTER=merlin VLM_RUNNER=seed
export VLM_APPROVED_COMMIT=54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_EGRESS_ATTEMPT=${VLM_EGRESS_ATTEMPT:-egress-a01}
export VLM_EGRESS_DIR=$VLM_SCRATCH/setup/$VLM_EGRESS_ATTEMPT/worker
export VLM_SUBMISSION_RECEIPT=$VLM_SCRATCH/setup/$VLM_EGRESS_ATTEMPT/submission.json
export VLM_OP=${VLM_OP:-$VLM_SCRATCH/runtime/op-2.41.0}
export VLM_OP_TOKEN_FILE=${VLM_OP_TOKEN_FILE:-$VLM_SCRATCH/private/runners-token}
HELPER=$REPO/experiments/2026-10-14-seed-onboarding-smoke/setup/merlin_egress_probe.py

if [[ ${1:-} == --checks ]]; then
  cd "$REPO"
  git diff --quiet "$VLM_APPROVED_COMMIT" HEAD -- . ':!experiments' \
    ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
  git diff --quiet HEAD -- . ':!experiments' \
    ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
  source "$REPO/devtools/cluster_env.sh"
  [[ -x "$VLM_OP" && -r "$VLM_OP_TOKEN_FILE" ]] || {
    echo 'secret-load: required op executable or token file unavailable'; exit 2;
  }
  # No credential values, op stderr or shell tracing reach task logs.
  vlm_load_secrets AZURE_SAS_TOKEN >/dev/null 2>&1 || {
    echo 'secret-load: failed; AZURE_SAS_TOKEN is required'; exit 2;
  }
  export _VLM_SECRETS_LOADED
  exec python3 "$HELPER" checks
fi

[[ $# == 0 && $VLM_EGRESS_ATTEMPT =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p "$(dirname "$VLM_EGRESS_DIR")"
mkdir "$VLM_EGRESS_DIR"  # Fresh attempt only; never overwrite a prior receipt.
export VLM_EGRESS_STARTED_AT
VLM_EGRESS_STARTED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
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
export VLM_JOB_ID
VLM_JOB_ID=$(python3 "$HELPER" job-id)
# Includes the file-based secret load, original <=300s reachability check and
# <=240s authenticated range probe. The outer native entrypoint adds a hard bound.
set +e
timeout --signal=TERM --kill-after=15s 600s bash "$0" --checks \
  2>&1 | tee "$VLM_EGRESS_DIR/checks.log"
statuses=("${PIPESTATUS[@]}")
set -e
code=${statuses[0]}
((code != 0 || statuses[1] == 0)) || code=${statuses[1]}
exit "$code"
