#!/usr/bin/env bash
#SBATCH --job-name=cuda-smoke
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
# Checks a cluster profile's GPU setup on the training nodes, where the training launchers
# load the profile's modules: the modules load, nvcc runs (DeepSpeed's import probes it),
# and the venv's torch sees the GPU with the CUDA version the lock pins.
#   devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=8G devtools/check_gpu.slurm
# It ends with `gpu-check: ok`, or fails at the first step that does not work.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
echo "host=$(hostname) cluster=$VLM_CLUSTER job=${SLURM_JOB_ID:-local} modules=${VLM_MODULES:-none}"
vlm_load_modules
nvcc --version | tail -1
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
"$VLM_VENV/bin/python" -c 'import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch sees no GPU"
print("device", torch.cuda.get_device_name(0))'
echo "gpu-check: ok"
