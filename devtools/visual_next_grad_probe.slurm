#!/bin/bash
#SBATCH --job-name=visual-next-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --output=logs/visual_next_probe_%j.log
#SBATCH --error=logs/visual_next_probe_%j.log

# Dedicated one-GPU/no-ZeRO semantic gradient probe. Checkpoint continuity is
# intentionally owned by the four-rank campaign launcher's resume-* modes.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "${REPO}"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export DS_SKIP_CUDA_CHECK=1
# This launcher requires an absolute local WDS path. Avoid parsing the Azure MSC
# profile (and therefore requiring unrelated Azure credentials) for local EPath.
export MSC_CONFIG=/dev/null

PROBE_FAMILY="${PROBE_FAMILY:?nce or nextlat}"
case "${PROBE_FAMILY}" in
  nce) CONFIG_NAME=exp-visual-next-probe-nce ;;
  nextlat) CONFIG_NAME=exp-visual-next-probe-nextlat ;;
  *) echo "PROBE_FAMILY must be nce|nextlat" >&2; exit 2 ;;
esac
: "${VLM_STAGE1_WDS:?set the absolute local OneVision-1.5 Mid-Training WDS directory}"
[[ "${VLM_STAGE1_WDS}" = /* && -d "${VLM_STAGE1_WDS}" ]] || exit 2
: "${VISUAL_NEXT_PROBE_ROOT:?set probe output root}"
[[ "${VISUAL_NEXT_PROBE_ROOT}" = /* ]] || {
  echo "VISUAL_NEXT_PROBE_ROOT must be absolute" >&2
  exit 2
}
RUN_DIR="${VISUAL_NEXT_PROBE_ROOT}/${PROBE_FAMILY}/job-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}"
mkdir -p "$(dirname "${RUN_DIR}")"
mkdir "${RUN_DIR}" # atomic unique probe attempt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GRAD_PROBE=1 GRAD_PROBE_EVERY=1 GRAD_PROBE_REQUIRE_VISUAL_AUX=1

echo "semantic grad probe family=${PROBE_FAMILY} run_dir=${RUN_DIR}"
srun --kill-on-bad-exit=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --cpu-bind=cores \
  python -u -m vlm -cn "${CONFIG_NAME}" dataset.num_workers=8 \
  trainer.deepspeed=null trainer.gradient_accumulation_steps=1 trainer.max_steps=10 \
  trainer.save_strategy=no trainer.milestone_save_steps=[] trainer.report_to=none \
  trainer.output_dir="${RUN_DIR}" hydra.run.dir="${RUN_DIR}/hydra"
