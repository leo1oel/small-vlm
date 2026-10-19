#!/usr/bin/env bash
# Native prequeue: prepare, wait for evidence, then run the original campaign.
set -euo pipefail
umask 077
export VLM_CLUSTER=merlin VLM_RUNNER=seed
export VLM_EXPERIMENT=2026-10-14-p1a-e11-factorial-0p6b
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export PYTHONUNBUFFERED=1
export VLM_RUNTIME_ROOT=/tmp/small-vlm-seed-runtime
export VLM_VENV=$VLM_RUNTIME_ROOT/venvs/small-vlm
export VLM_NAS_RECAP=$VLM_SCRATCH/datasets/encoder-recap-clean-v1
export VLM_DATA_RECEIPT=$VLM_NAS_RECAP/download-completion.json
export VLM_RECAP_WDS=/tmp/small-vlm-seed-data/encoder-recap-clean-v1
export VLM_OP=$VLM_SCRATCH/runtime/op-2.41.0
export VLM_OP_TOKEN_FILE=$VLM_SCRATCH/private/runners-token
export VLM_WANDB_MODE=${VLM_WANDB_MODE:-online} WANDB_MODE=${WANDB_MODE:-online}
export AUTO_REQUEUE=0 RESUME=0 RETURN_CHECKPOINTS=0 PYTHONDONTWRITEBYTECODE=1
unset VLM_SEGMENT_STEPS VLM_SEGMENT_END_STEP VLM_TORCHRUN_DRY
export VLM_CUDA_HOME=$VLM_RUNTIME_ROOT/cuda13/usr/local/cuda-13.0
export VLM_CUDA_COMPAT_DIR=$VLM_CUDA_HOME/compat
export CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
export PATH=$VLM_VENV/bin:$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$REPO/src:$REPO/devtools
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
HERE=$REPO/experiments/$VLM_EXPERIMENT/setup
source "$REPO/devtools/cluster_env.sh"
if [[ ${1:-} == --eval || ${1:-} == --judge ]]; then
  source "$REPO/devtools/cluster_env.sh"
  export WANDB_MODE=disabled
  if [[ $1 == --eval ]]; then
    eval_visible=${CUDA_VISIBLE_DEVICES:-0}
    export CUDA_VISIBLE_DEVICES=${eval_visible%%,*}
    exec bash "$REPO/devtools/eval_precision_control.slurm" "$CHECKPOINT" "$EVAL_OUTPUT"
  fi
  export CUDA_VISIBLE_DEVICES=''
  vlm_load_secrets AZURE_OPENAI_ENDPOINT AZURE_OPENAI_API_KEY AZURE_OPENAI_DEPLOYMENT AZURE_OPENAI_API_VERSION >/dev/null 2>&1 || exit 2
  export _VLM_SECRETS_LOADED
  exec bash "$REPO/devtools/eval_capeval_judge.slurm"
fi
if [[ ${1:-} == --train ]]; then
  source "$REPO/devtools/cluster_env.sh"
  vlm_load_secrets WANDB_API_KEY >/dev/null 2>&1 || { echo 'required training secret unavailable'; exit 2; }
  export _VLM_SECRETS_LOADED
  cd "$REPO"
  vlm_load_modules
  campaign_args=("$VLM_CAMPAIGN_ARM" --size 0.6b --seed "$VLM_CAMPAIGN_SEED" --schedule cosine --mode "${VLM_CAMPAIGN_MODE:-full}")
  # Use the original plan with the original runtime environment. Only first-slice
  # creation is serialized; all training processes run concurrently after this.
  source "$VLM_VENV/bin/activate"
  export HF_HOME="$VLM_HF_HOME" DS_SKIP_CUDA_CHECK=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
  export MSC_CACHE_DIR=${MSC_CACHE_DIR:-$VLM_SCRATCH/msc-cache/job-${SLURM_JOB_ID:-local}}
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$VLM_SCRATCH/cache/triton} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$VLM_SCRATCH/cache/inductor}
  python - "${campaign_args[@]}" <<'PYPLAN'
import fcntl
import os
from pathlib import Path
import subprocess
import sys
root = Path(os.environ["VLM_RUNS_ROOT"]) / os.environ["VLM_EXPERIMENT"]
root.mkdir(parents=True, exist_ok=True)
with (root / ".slice-plan.lock").open("a") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    subprocess.run([sys.executable, "devtools/campaign.py", "plan", *sys.argv[1:]],
                   check=True, stdout=subprocess.DEVNULL)
PYPLAN
  exec bash devtools/train_campaign.slurm "${campaign_args[@]}"
fi
[[ $# == 0 ]] || exit 2
exec /usr/bin/python3 "$HERE/native_campaign_a02.py"
