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
: "${VLM_EVAL_VENV:=$VLM_SCRATCH/venvs/small-vlm-t214-eval}"
: "${VLM_MODULES:=gcc/13.4.0 cuda/13.0.0}"
: "${VLM_MODULE_INIT:=/opt/ohpc/admin/lmod/lmod/init/bash}"
# That init script defines `module` but not the tree it searches, so a job submitted
# from a shell that never ran /etc/profile.d (an agent's) needs MODULEPATH built too.
: "${VLM_MODULE_PATH_INIT:=/etc/profile.d/modules.sh}"
# Compute nodes reach api.wandb.ai (the W&B probe of devtools/check_egress.slurm on
# gpu-h200 and gpu-h200-mig, 2026-10-11), so runs log online.
: "${VLM_WANDB_MODE:=online}"
# GPFS scratch loads compiled helpers and supports flock (devtools/worker_preflight.slurm),
# so the caches stay where the launchers put them.
: "${VLM_LOCAL_CACHE:=}"
# sbatch options for each job shape, read by the submitting shell (source this file there):
# 4-GPU training, one-GPU evaluation (a MIG slice) and API-only jobs such as the CAPEval
# judge (no GPU: Tillicum bills GPU hours only, and its default partition takes the job).
: "${VLM_SBATCH_TRAIN:=--account=video --qos=normal --partition=gpu-h200 --gpus=h200:4 --cpus-per-task=32 --mem=500G}"
: "${VLM_SBATCH_EVAL:=--account=video --qos=normal --partition=gpu-h200-mig --gpus=1 --cpus-per-task=1 --mem=30G}"
: "${VLM_SBATCH_API:=--account=video --qos=normal --cpus-per-task=2 --mem=8G}"
# The slices of devtools/campaign.py (submit.sh slice): GPUs per node, the GPU type for
# --gpus-per-node, and the CPUs and memory each GPU brings (64 CPUs and 2 TB per 8-GPU node).
: "${VLM_GPUS_PER_NODE:=8}"
: "${VLM_GPU_TYPE:=h200}"
: "${VLM_CPUS_PER_GPU:=8}"
: "${VLM_MEM_PER_GPU:=125G}"
