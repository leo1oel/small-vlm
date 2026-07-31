#!/bin/bash
# Seal once on the login node, submit MODE=convert as an array, then submit one
# MODE=finalize job with an afterok dependency on the complete array.
# Exact commands (after exporting absolute HF_HOME and OUT and running `seal`):
#   convert_id=$(sbatch --parsable --export=ALL,MODE=convert,HF_HOME,OUT devtools/prepare_visual_next_stage1.slurm)
#   sbatch --array=0 --dependency="afterok:${convert_id}" --export=ALL,MODE=finalize,HF_HOME,OUT devtools/prepare_visual_next_stage1.slurm
# The initial pass converts the first 371 lexical files, matching the reviewed
# over-provisioned 4M recipe. If valid rows are unexpectedly below 4M, resubmit
# with SOURCE_LIMIT=439; committed sources are skipped and only the top-up runs.
# If any task times out, rerun the same convert command and depend a new
# finalizer on that successful array; Slurm timeout requeue is not assumed.
#SBATCH --job-name=vn-s1-data
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=190G
#SBATCH --time=23:45:00
#SBATCH --array=0-7
#SBATCH --output=logs/visual_next_s1_data_%A_%a.out
#SBATCH --error=logs/visual_next_s1_data_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the small-vlm repository root}"
: "${HF_HOME:?set an absolute scrubbed HF cache path}"
: "${OUT:?set an absolute scrubbed output path}"
[[ "${HF_HOME}" = /gpfs/scrubbed/* ]] || { echo "HF_HOME must be under /gpfs/scrubbed" >&2; exit 2; }
[[ "${OUT}" = /gpfs/scrubbed/* ]] || { echo "OUT must be under /gpfs/scrubbed" >&2; exit 2; }

export HF_HOME
MODE=${MODE:-convert}
case "${MODE}" in
  convert)
    : "${ARRAY_COUNT:=8}"
    : "${SOURCE_LIMIT:=371}"
    [[ "${SLURM_ARRAY_TASK_COUNT:?submit as an array}" -eq "${ARRAY_COUNT}" ]] || { echo "array size must equal ARRAY_COUNT" >&2; exit 2; }
    uv run --no-sync python -u devtools/prepare_visual_next_stage1.py convert \
      --output-root "${OUT}" --image-workers "${SLURM_CPUS_PER_TASK}" \
      --task-id "${SLURM_ARRAY_TASK_ID}" --num-tasks "${ARRAY_COUNT}" \
      --source-limit "${SOURCE_LIMIT}"
    ;;
  finalize)
    [[ "${SLURM_ARRAY_TASK_COUNT:-1}" -eq 1 ]] || { echo "finalize must be submitted with --array=0" >&2; exit 2; }
    uv run --no-sync python -u devtools/prepare_visual_next_stage1.py finalize \
      --output-root "${OUT}" --energon "${PWD}/.venv/bin/energon"
    ;;
  *) echo "MODE must be convert or finalize" >&2; exit 2 ;;
esac
