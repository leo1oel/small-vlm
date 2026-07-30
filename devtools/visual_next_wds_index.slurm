#!/bin/bash
# Resumable CPU/indexing job. Submit one role at a time; never run the full scan
# on a login process. Requeue resumes at the first uncommitted shard.
#
# Bee:
# ROLE=bee DATASET_NAME=bee-stage2 DATASET_VERSION=<immutable-version> \
# CLEANUP_POLICY=none WDS_ROOT=/gpfs/scrubbed/jiawei/breen06-real/local-data/bee_stage2/train-wds \
# OUT=/gpfs/scrubbed/$USER/visual-next-ref/bee sbatch devtools/visual_next_wds_index.slurm
# Honey (campaign-clean policy is mandatory):
# ROLE=clean_honey DATASET_NAME=Honey-Data-1M DATASET_VERSION=<immutable-version> \
# CLEANUP_POLICY=strip-empty-think-v1 WDS_ROOT=/gpfs/scrubbed/jiawei/breen06-real/local-data/Honey-Data-1M/train-wds \
# OUT=/gpfs/scrubbed/$USER/visual-next-ref/clean-honey sbatch devtools/visual_next_wds_index.slurm
#SBATCH --job-name=vn-ref-index
#SBATCH --partition=ckpt
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/visual_next_ref_%j.out
#SBATCH --error=logs/visual_next_ref_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repository root}"
: "${ROLE:?set bee or clean_honey}"
: "${DATASET_NAME:?set immutable dataset name}"
: "${DATASET_VERSION:?set immutable dataset version; do not use latest}"
: "${CLEANUP_POLICY:?set none or strip-empty-think-v1}"
: "${WDS_ROOT:?set prepared WDS directory}"
: "${OUT:?set persistent output directory}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --no-sync python -u devtools/visual_next_wds_index.py \
  --wds-root "${WDS_ROOT}" --output-dir "${OUT}" --role "${ROLE}" \
  --dataset-name "${DATASET_NAME}" --dataset-version "${DATASET_VERSION}" \
  --cleanup-policy "${CLEANUP_POLICY}"
