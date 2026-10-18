# shellcheck shell=bash
# Sourced by the campaign launchers: one torchrun line for a slice of one or several nodes.
#
# vlm_torchrun <nproc_per_node> <torchrun program and args...>
#   On one node it runs `torchrun --standalone`. Inside a Slurm job of several nodes it
#   starts one torchrun per node with `srun --ntasks-per-node=1`, and the ranks find each
#   other through c10d rendezvous on the job's first node (MASTER_ADDR, a port derived
#   from the job id, rendezvous id = the job id). Every rank then sees the global RANK
#   and WORLD_SIZE, which the energon loader shards by.
#   VLM_TORCHRUN_PORT overrides the port; VLM_TORCHRUN_DRY=1 prints the command instead.

vlm_torchrun() {
  local nproc="$1" nodes="${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}" cmd
  shift
  if ((nodes <= 1)); then
    cmd=(torchrun --standalone --nnodes=1 --nproc_per_node="$nproc" "$@")
  else
    local master port
    master="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
    port="${VLM_TORCHRUN_PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}"
    # srun no longer inherits --cpus-per-task from the batch step (Slurm 22.05+), which
    # would pin each node's torchrun and all its ranks to one CPU.
    export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-${SRUN_CPUS_PER_TASK:-1}}"
    cmd=(srun --nodes="$nodes" --ntasks-per-node=1 --kill-on-bad-exit=1
      torchrun --nnodes="$nodes" --nproc_per_node="$nproc"
      --rdzv_backend=c10d --rdzv_endpoint="$master:$port" --rdzv_id="${SLURM_JOB_ID:-local}"
      "$@")
  fi
  echo "vlm_torchrun: ${cmd[*]}" >&2
  if [[ "${VLM_TORCHRUN_DRY:-0}" == 1 ]]; then
    return 0
  fi
  "${cmd[@]}"
}
