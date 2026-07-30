#!/bin/bash
#SBATCH --job-name=visual-next-s1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/visual_next_%j.log
#SBATCH --error=logs/visual_next_%j.log

# One arm per submission; submit the four reviewed CONFIG_NAME values separately.
# This file prepares the topology only. Do not submit before ops approval.
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "${REPO}"
source .venv/bin/activate

CONFIG_NAME="${CONFIG_NAME:?set one visual-next arm config name}"
case "${CONFIG_NAME}" in
  exp-visual-next-c-nce-s1|exp-visual-next-c-nl-s1|exp-visual-next-n-nce-s1|exp-visual-next-n-nl-s1) ;;
  *) echo "unsupported CONFIG_NAME=${CONFIG_NAME}" >&2; exit 2 ;;
esac
: "${VLM_STAGE1_WDS:?set the absolute local Bee WDS directory}"
[[ "${VLM_STAGE1_WDS}" = /* && -d "${VLM_STAGE1_WDS}" ]] || {
  echo "VLM_STAGE1_WDS must be an existing absolute directory" >&2
  exit 2
}
: "${VISUAL_NEXT_OUTPUT_ROOT:?set the campaign output root}"
RUN_DIR="${VISUAL_NEXT_OUTPUT_ROOT}/${CONFIG_NAME}"
if [[ -e "${RUN_DIR}" && "${ALLOW_RESUME:-0}" != 1 && "${SLURM_RESTART_COUNT:-0}" = 0 ]]; then
  echo "refusing to overwrite existing run: ${RUN_DIR} (set ALLOW_RESUME=1 to resume)" >&2
  exit 2
fi
mkdir -p "${RUN_DIR}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR="$(hostname)"
export MASTER_PORT="${MASTER_PORT:-29517}"
export SMOKE_STEPS="${SMOKE_STEPS:-}"

echo "config=${CONFIG_NAME} run_dir=${RUN_DIR} wds=${VLM_STAGE1_WDS}"
srun --ntasks=4 --gpus-per-task=1 --cpus-per-task=8 --cpu-bind=cores bash -c '
  python - <<"PY"
import os
affinity = os.sched_getaffinity(0)
print(f"rank={os.environ.get('"'"'SLURM_PROCID'"'"')} affinity={sorted(affinity)}", flush=True)
assert len(affinity) >= 8, f"expected >=8 allocated CPUs, got {len(affinity)}"
PY
  extra=()
  if [[ -n "${SMOKE_STEPS}" ]]; then
    extra+=(trainer.max_steps="${SMOKE_STEPS}" trainer.save_strategy=no)
    extra+=(trainer.milestone_save_steps="[]" trainer.report_to=none)
  fi
  exec python -u -m torch.distributed.run \
    --nnodes=4 --nproc_per_node=1 --node_rank="${SLURM_PROCID}" \
    --rdzv_backend=c10d --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    -m vlm -cn "${CONFIG_NAME}" \
    trainer.output_dir="${RUN_DIR}" hydra.run.dir="${RUN_DIR}/hydra" "${extra[@]}"
'
