#!/usr/bin/env bash
#SBATCH --job-name=read-shock-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=08:00:00
# Matched Stage-2 read-shock control (experiments/2026-10-10-read-shock-control). All
# arms: the production ARM-E attn-copy continued-distill caption config, same data, seed
# and env, a complete 10k-step cosine schedule with the production 681-step linear
# warmup. Arms differ only in the text->image attention gate schedule
# (devtools/train_read_shock_control.py):
#   READ_SHOCK_ROOT=$VLM_RUNS_ROOT/<id> VLM_EXPERIMENT=<id> VLM_ARM=<arm> \
#     devtools/submit.sh train devtools/train_read_shock_control.slurm <baseline|delayed|ramp>
# The ramp arm also needs RAMP_STEPS and RAMP_SHAPE (the experiment used 1000, log and
# RAMP_START_GATE=1e-14). SMOKE=1 stops after 4 optimizer steps with the full horizon.
# NPROC (default 4) is the torchrun rank count; only a smoke may use fewer, for a short
# QoS that allows one GPU (NPROC=1 with --gpus=1), because the effective batch is per rank.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
# The campaign root is required, so a relaunch never resumes a finished campaign.
ROOT=${READ_SHOCK_ROOT:?set READ_SHOCK_ROOT to a new campaign directory}
ARM=${1:?baseline, delayed or ramp}
case "$ARM" in
  baseline) SCHEDULE=(--block-steps 0 --ramp-steps 0) ;;
  delayed) SCHEDULE=(--block-steps 681 --ramp-steps 0) ;;
  ramp) SCHEDULE=(--block-steps 681 --ramp-steps "${RAMP_STEPS:?}" --ramp-shape "${RAMP_SHAPE:?}"
                  --ramp-start-gate "${RAMP_START_GATE:-0.001}") ;;
  *) exit 2 ;;
esac
CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
OUT="$ROOT/$ARM"
MAX_STEPS=10000
NPROC=${NPROC:-4}
if [[ "${SMOKE:-0}" == 1 ]]; then
  export VLM_SEGMENT_STEPS=4
  OUT="$OUT-smoke"
elif [[ "$NPROC" != 4 ]]; then
  echo "a full run needs 4 ranks (NPROC=$NPROC): the effective batch is part of the experiment" >&2
  exit 2
fi
cd "$REPO"
source devtools/run_dir_guard.sh
guard_run_dir "$OUT" "$MAX_STEPS"
mkdir -p "$OUT"
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
vlm_wandb_env "$OUT" "read-shock-$ARM"
echo "schedule=${SCHEDULE[*]}" > "$OUT/schedule-${SLURM_JOB_ID}.txt"
source devtools/launcher_provenance.sh
write_provenance "$OUT"
torchrun --standalone --nproc_per_node="$NPROC" devtools/train_read_shock_control.py "${SCHEDULE[@]}" \
  -cn "$CONFIG" trainer.output_dir="$OUT" trainer.run_name="$WANDB_NAME" \
  trainer.max_steps="$MAX_STEPS" trainer.warmup_steps=681 trainer.save_steps=1000 \
  "trainer.milestone_save_steps=[0,100,250,500,681,750,1000,1500,2000,3000,5000,7500,10000]" \
  trainer.save_total_limit=2 hydra.run.dir="$OUT/hydra"
