# shellcheck shell=bash
# Sourced through devtools/cluster_env.sh, so every training launcher logs to the one
# W&B project the same way (docs/running-experiments.md#weights-and-biases).
#
# vlm_wandb_env <wandb_dir> <arm> [group]
#   Exports the W&B settings for one training run and sets WANDB_NAME, which the launcher
#   passes as trainer.run_name (the HF Trainer gives run_name to wandb.init as its name).
#   - Project small-vlm under entity leonardo666-tsinghua-university (WANDB_PROJECT and
#     WANDB_ENTITY override them).
#   - With VLM_EXPERIMENT (the spec id, e.g. 2026-10-10-read-shock-control) exported at
#     submission, the group is the spec id and the name `<id>/<arm>`; VLM_ARM overrides
#     <arm> so a run can carry the arm name the spec's jobs list uses. Without it, the name
#     is <arm> and the group is [group], as the launchers named their runs before.
#   - Tags name the experiment, the arm, the cluster and the runner; the trainer adds the
#     same plus the commit to the run config (vlm.train.run_metadata).
#   - The mode is WANDB_MODE if set, else the profile's VLM_WANDB_MODE: online where
#     compute nodes reach api.wandb.ai (devtools/check_egress.slurm), else offline,
#     uploaded later from the login node by `devtools/experiments.py wandb <id>`. It loads
#     the secrets in every mode (a streaming run needs AZURE_SAS_TOKEN either way), and an
#     online run without WANDB_API_KEY logs offline.
#   - WANDB_DIR is <wandb_dir> unless set; caches go under VLM_SCRATCH, off the home quota.
#   - An online run's id is fixed by its directory and name, so a resumed or requeued job
#     continues the same run.

vlm_wandb_env() {
  local dir="$1" arm="${VLM_ARM:-$2}" group="${3:-}" tags=() tag
  export WANDB_ENTITY="${WANDB_ENTITY:-leonardo666-tsinghua-university}"
  export WANDB_PROJECT="${WANDB_PROJECT:-small-vlm}"
  export WANDB_DIR="${WANDB_DIR:-$dir}"
  export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$VLM_SCRATCH/wandb/cache}"
  export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-$VLM_SCRATCH/wandb/config}"
  export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$VLM_SCRATCH/wandb/data}"
  export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-$VLM_SCRATCH/wandb/artifacts}"
  mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR"
  export VLM_ARM="$arm"
  if [[ -n "${VLM_EXPERIMENT:-}" ]]; then
    export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$VLM_EXPERIMENT}"
    export WANDB_NAME="${WANDB_NAME:-$VLM_EXPERIMENT/$arm}"
  else
    [[ -n "$group" ]] && export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$group}"
    export WANDB_NAME="${WANDB_NAME:-$arm}"
  fi
  for tag in "${VLM_EXPERIMENT:-}" "arm:$arm" "cluster:${VLM_CLUSTER:-}" "runner:${VLM_RUNNER:-tillicum}"; do
    [[ -n "$tag" && "$tag" != *: ]] && tags+=("$tag")
  done
  export WANDB_TAGS="${WANDB_TAGS:-$(IFS=,; echo "${tags[*]}")}"
  if [[ -z "${VLM_GIT_COMMIT:-}" ]]; then
    VLM_GIT_COMMIT="$(git -C "${REPO:-.}" rev-parse HEAD 2>/dev/null || echo unknown)"
    export VLM_GIT_COMMIT
  fi
  export WANDB_MODE="${WANDB_MODE:-${VLM_WANDB_MODE:-offline}}"
  vlm_load_secrets || true
  if [[ "$WANDB_MODE" == online && -z "${WANDB_API_KEY:-}" ]] && ! grep -qs 'api.wandb.ai' "$HOME/.netrc"; then
    echo "vlm_wandb_env: no WANDB_API_KEY; logging offline for a later \`experiments.py wandb\` upload" >&2
    export WANDB_MODE=offline
  fi
  if [[ "$WANDB_MODE" == online && -z "${WANDB_RUN_ID:-}" ]]; then
    WANDB_RUN_ID="$(printf '%s|%s' "$WANDB_DIR" "$WANDB_NAME" | sha256sum | cut -c1-16)"
    export WANDB_RUN_ID WANDB_RESUME="${WANDB_RESUME:-allow}"
  fi
  echo "vlm_wandb_env: $WANDB_MODE run $WANDB_NAME in $WANDB_ENTITY/$WANDB_PROJECT group ${WANDB_RUN_GROUP:-none}" >&2
}
