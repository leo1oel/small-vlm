#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_JOB:?set TRAIN_JOB to the Slurm training job id}"
: "${RUN_DIR:?set RUN_DIR to the vision-distill run directory}"
: "${OUT_ROOT:?set OUT_ROOT for attentive-probe outputs}"
: "${LOG_ROOT:?set LOG_ROOT for attentive-probe Slurm logs}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${OUT_ROOT}" "${LOG_ROOT}"

steps=()
for ((step = 313; step <= 6000; step += 313)); do
  steps+=("${step}")
done
steps+=(6000)

for step in "${steps[@]}"; do
  checkpoint="${RUN_DIR}/checkpoint-${step}"
  marker="${OUT_ROOT}/step-${step}.submitted"
  while [[ ! -s "${checkpoint}/model.safetensors" || ! -s "${checkpoint}/vision_distill_config.json" ]]; do
    state="$(sacct -j "${TRAIN_JOB}" --starttime 2020-01-01 -X -n -o State 2>/dev/null | head -1 | xargs || true)"
    case "${state}" in
      FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*)
        echo "training job ${TRAIN_JOB} ended as ${state} before checkpoint-${step}" >&2
        exit 1
        ;;
    esac
    sleep 30
  done
  [[ -s "${marker}" ]] && continue
  job_id="$(sbatch \
    --parsable \
    --job-name="attn-in-${step}" \
    --partition=gpu-h200 --account=video --qos=normal \
    --nodes=1 --ntasks=1 --gpus=h200:4 --cpus-per-task=32 --mem=480G \
    --time=01:00:00 \
    --output="${LOG_ROOT}/imagenet-attn-step${step}-%j.out" \
    --error="${LOG_ROOT}/imagenet-attn-step${step}-%j.out" \
    --wrap="set -euo pipefail
cd '${REPO}'
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH='${REPO}/src'
export WANDB_DIR=/gpfs/scrubbed/jiawei/vision-distill-stage1/wandb
torchrun --standalone --nproc_per_node=4 devtools/imagenet_vision_distill_probe.py '${RUN_DIR}' --step '${step}' --imagenet-root /gpfs/datasets/imagenet --output-dir '${OUT_ROOT}/step-${step}' --epochs 1 --batch-size 1024 --val-batch-size 1024 --lr 1e-3 --weight-decay 0.01 --workers 8 --seed 0 --wandb-project small-vlm")"
  printf '%s\n' "${job_id}" >"${marker}"
  echo "submitted checkpoint-${step} attentive probe as ${job_id}"
done
