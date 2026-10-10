# shellcheck shell=bash
# Sourced by the training launchers so a default submission never reuses a finished
# run directory (audit 3, section 3.6).
#
# guard_run_dir <run_dir> <max_steps>
#   Refuses (exit 3) when <run_dir> already holds a checkpoint at or past max_steps,
#   and (exit 4) when it holds any checkpoint unless the caller opted in with
#   RESUME=1 or Slurm is requeueing this same job (SLURM_RESTART_COUNT > 0).
#   A directory without checkpoints is treated as a fresh run.

newest_checkpoint_step() {
  local run_dir="$1" newest=-1 path step
  for path in "$run_dir"/checkpoint-*; do
    [[ -d "$path" ]] || continue
    step="${path##*/checkpoint-}"
    [[ "$step" =~ ^[0-9]+$ ]] || continue
    ((10#$step > newest)) && newest=$((10#$step))
  done
  echo "$newest"
}

guard_run_dir() {
  local run_dir="$1" max_steps="$2" newest
  newest="$(newest_checkpoint_step "$run_dir")"
  if ((newest < 0)); then
    return 0
  fi
  if ((newest >= max_steps)); then
    echo "refusing to train: $run_dir already holds checkpoint-$newest at or past max_steps=$max_steps (a finished run); choose a new run directory" >&2
    exit 3
  fi
  if [[ "${RESUME:-0}" != 1 && "${SLURM_RESTART_COUNT:-0}" == 0 ]]; then
    echo "refusing to train: $run_dir already holds checkpoint-$newest; set RESUME=1 to continue that run or choose a new run directory" >&2
    exit 4
  fi
}
