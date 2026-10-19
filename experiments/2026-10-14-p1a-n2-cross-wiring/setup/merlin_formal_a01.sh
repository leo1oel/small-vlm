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
export VLM_OP=$VLM_SCRATCH/runtime/op-2.41.0 VLM_OP_TOKEN_FILE=$VLM_SCRATCH/private/runners-token
export AUTO_REQUEUE=0 RESUME=0 RETURN_CHECKPOINTS=0
if [[ ${1:-} == --train ]]; then
  shift
  cd "$REPO"
  source "$REPO/devtools/cluster_env.sh"
  vlm_load_secrets WANDB_API_KEY >/dev/null 2>&1 || { echo 'required training secret unavailable'; exit 2; }
  export _VLM_SECRETS_LOADED
  source "$VLM_VENV/bin/activate"
  campaign_args=("$@")
  python - "${campaign_args[@]}" <<'PYPLAN'
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
root = Path(os.environ["VLM_RUNS_ROOT"]) / os.environ["VLM_EXPERIMENT"]
root.mkdir(parents=True, exist_ok=True)
lock = root / ".slice-plan.lock.d"
worker = Path(os.environ["VLM_WORKER_DIR"])
scratch = Path(os.environ["VLM_SCRATCH"])
stops = [scratch / "setup/STOP", worker.parents[2] / "STOP",
         worker.parents[1] / "STOP", worker.parent / "STOP"]
end = time.monotonic() + 120
while True:
    if any(p.exists() for p in stops):
        raise RuntimeError("STOP requested before campaign plan")
    try:
        lock.mkdir()
        break
    except FileExistsError:
        if time.monotonic() >= end:
            raise TimeoutError("campaign plan lock busy; no stale-lock removal")
        time.sleep(0.25)
owner = {"token": uuid.uuid4().hex, "job_id": os.environ["VLM_JOB_ID"], "pid": os.getpid()}
owner_path = lock / "owner.json"
with owner_path.open("x") as handle:
    json.dump(owner, handle, sort_keys=True)
    handle.flush()
    os.fsync(handle.fileno())
try:
    if any(p.exists() for p in stops):
        raise RuntimeError("STOP requested before campaign plan")
    subprocess.run([sys.executable, "devtools/campaign.py", "plan", *sys.argv[1:]],
                   check=True, stdout=subprocess.DEVNULL)
finally:
    if json.loads(owner_path.read_text()) != owner:
        raise RuntimeError("campaign plan lock ownership changed; preserve evidence")
    owner_path.unlink()
    lock.rmdir()
PYPLAN
  exec bash devtools/train_campaign.slurm "${campaign_args[@]}"
fi
[[ $# == 0 ]] || exit 2
exec /usr/bin/python3 "$REPO/experiments/2026-10-14-p1a-n2-cross-wiring/setup/native_formal_a01.py"
