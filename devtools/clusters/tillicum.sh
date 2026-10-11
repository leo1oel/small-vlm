# shellcheck shell=bash
# Tillicum, the captain's cluster (docs/clusters/tillicum.md). Sourced through
# devtools/cluster_env.sh; each value applies only when the environment leaves it unset.
: "${VLM_SCRATCH:=/gpfs/scrubbed/jiawei}"
: "${VLM_HF_HOME:=$VLM_SCRATCH/hf}"
: "${VLM_RUNS_ROOT:=$VLM_SCRATCH/vision-distill-stage1}"
: "${VLM_CHECKPOINTS:=$VLM_SCRATCH/vision-distill-stage1}"
: "${VLM_DATASETS:=$VLM_SCRATCH/datasets}"
: "${VLM_IMAGENET:=/gpfs/datasets/imagenet}"
: "${VLM_BENCHMARKS:=$VLM_SCRATCH/benchmarks}"
: "${VLM_COCO1000:=/gpfs/projects/krishna/jiaweigu/small-vlm/artifacts/paper-heldout-20261002-coco-val1000}"
: "${VLM_VENV:=$VLM_SCRATCH/venvs/small-vlm-t214}"
: "${VLM_MODULES:=gcc/13.4.0 cuda/13.0.0}"
: "${VLM_MODULE_INIT:=/usr/share/lmod/lmod/init/bash}"
: "${VLM_BWS_PROJECT_ID:=516707fb-4114-435f-9670-b4e000d55af3}" # small-vlm-runners
# Compute nodes reach api.wandb.ai (devtools/check_wandb_egress.slurm on gpu-h200 and
# gpu-h200-mig, 2026-10-11), so runs log online.
: "${VLM_WANDB_MODE:=online}"
