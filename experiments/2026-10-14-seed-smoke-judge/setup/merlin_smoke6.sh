#!/usr/bin/env bash
# Exact original evaluation entrypoints under native Merlin; no submit/retry.
set -euo pipefail
umask 077
export VLM_CLUSTER=merlin VLM_RUNNER=seed
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_RUNTIME_ROOT=/tmp/small-vlm-seed-runtime
export VLM_VENV=$VLM_RUNTIME_ROOT/venvs/small-vlm
export VLM_RUNTIME_ARCHIVE=$VLM_SCRATCH/runtime/smoke1-54d535b-runtime.tar
export VLM_RUNTIME_SHA256=b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180
export VLM_CUDA_HOME=$VLM_RUNTIME_ROOT/cuda13/usr/local/cuda-13.0
export VLM_CUDA_COMPAT_DIR=$VLM_CUDA_HOME/compat
export CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
export PATH=$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$VLM_VENV/bin:$PATH
export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$REPO/src:$REPO/devtools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export VLM_WANDB_MODE=disabled WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLM_OP=$VLM_SCRATCH/runtime/op-2.41.0
export VLM_OP_TOKEN_FILE=$VLM_SCRATCH/private/runners-token
source "$REPO/devtools/cluster_env.sh"
if [[ ${1:-} == --original ]]; then
  [[ $# == 1 ]]
  cd "$REPO"
  if [[ $VLM_SMOKE6_MODE == scores || $VLM_SMOKE6_MODE == captions ]]; then
    "$VLM_VENV/bin/python" - <<'PY'
import json, os, socket, subprocess
from pathlib import Path
import torch
ips = set(subprocess.check_output(['hostname', '-I'], text=True, timeout=10).split())
if socket.gethostname().split('.')[0] in {'n124-174-050', 'n124-173-212'} or ips & {'10.124.174.50', '10.124.173.212'}:
    raise RuntimeError('known-fault host/IP')
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError('exactly one visible CUDA GPU required')
properties = torch.cuda.get_device_properties(0)
uuid = str(properties.uuid)
if not uuid.startswith('GPU-'): uuid = 'GPU-' + uuid
if 'H100' not in properties.name or uuid in {'GPU-f20547d1-ef13-fcbb-6672-d8c0b52c3818', 'GPU-6ed5f78c-48c5-22ee-f058-5a66bc1ba898'}:
    raise RuntimeError('unexpected or known-fault GPU')
with (Path(os.environ['VLM_SMOKE_DIR']) / 'device.json').open('x') as f:
    json.dump({'host': socket.gethostname(), 'ips': sorted(ips), 'gpu_uuid': uuid,
               'gpu_name': properties.name, 'visible_gpus': 1}, f, indent=2)
PY
    exec bash "$REPO/devtools/eval_tier_a.slurm" "$CHECKPOINT" "$OUTPUT_DIR" "$VLM_SMOKE6_MODE"
  elif [[ $VLM_SMOKE6_MODE == summary ]]; then
    source "$VLM_VENV/bin/activate"
    exec python -u devtools/eval_stats.py summarize "$OUTPUT_DIR"
  elif [[ $VLM_SMOKE6_MODE == judge-check || $VLM_SMOKE6_MODE == fixed-captions || $VLM_SMOKE6_MODE == judge ]]; then
    vlm_load_secrets AZURE_OPENAI_ENDPOINT AZURE_OPENAI_API_KEY AZURE_OPENAI_DEPLOYMENT AZURE_OPENAI_API_VERSION >/dev/null 2>&1 || {
      echo 'required judge secrets unavailable'; exit 2;
    }
    export _VLM_SECRETS_LOADED
    exec bash "$REPO/devtools/eval_capeval_judge.slurm"
  fi
  exit 2
fi
[[ $# == 0 ]]
exec /usr/bin/python3 "$REPO/experiments/2026-10-14-seed-smoke-judge/setup/native_smoke6.py"
