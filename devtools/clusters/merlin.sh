# shellcheck shell=bash
# Runner seed on Merlin/Arnold. Setup draft; scheduler adapter and GPU checks pending.
# This file specifies paths only. It does not submit jobs or alter their slice shapes.
: "${VLM_RUNNER:=seed}"
: "${VLM_CLUSTER:=merlin}"
: "${VLM_SCRATCH:=/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}"
: "${VLM_HF_HOME:=$VLM_SCRATCH/hf}"
: "${VLM_RUNS_ROOT:=$VLM_SCRATCH/runs}"
: "${VLM_CHECKPOINTS:=$VLM_SCRATCH/checkpoints}"
: "${VLM_DATASETS:=$VLM_SCRATCH/datasets}"
# Operator-selected distribution source for future launch preparation. A path is
# not a readiness receipt; submitted frozen jobs retain their recorded route.
: "${VLM_RECAP_HDFS:=hdfs://harunava/home/byte_malia_gcp_aiic/liushuai/small-vlm/datasets/encoder-recap-clean-v1}"
: "${VLM_RECAP_HDFS_RECEIPT:=$VLM_SCRATCH/setup/hdfs-mirror-a02/completion.json}"
: "${VLM_IMAGENET:=$VLM_DATASETS/imagenet}"
: "${VLM_BENCHMARKS:=$VLM_SCRATCH/benchmarks}"
: "${VLM_COCO1000:=$VLM_BENCHMARKS/paper-heldout-20261002-coco-val1000}"
: "${VLM_VENV:=/tmp/small-vlm-seed-runtime/venvs/small-vlm}"
: "${VLM_EVAL_VENV:=$VLM_SCRATCH/venvs/small-vlm-eval}"
: "${VLM_MODULES:=}"
: "${VLM_MODULE_INIT:=}"
: "${VLM_WANDB_MODE:=offline}"
# Worker NAS cannot load compiled helpers (Smoke 1), so their caches go to worker /tmp.
: "${VLM_LOCAL_CACHE:=/tmp}"
: "${VLM_GPUS_PER_NODE:=8}"
: "${VLM_GPU_TYPE:=}"
: "${VLM_CPUS_PER_GPU:=8}"
: "${VLM_MEM_PER_GPU:=125G}"
# There is no sbatch on this cluster. Native submission and dependency handling must
# be implemented and checked before using submit.sh or the campaign submission DAG.
export VLM_RUNNER VLM_CLUSTER
