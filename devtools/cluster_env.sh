# shellcheck shell=bash
# Sourced by the launchers right after REPO is set, so one launcher runs on any cluster
# that has a profile (docs/clusters/TEMPLATE.md lists what a profile defines).
#
# Sources devtools/clusters/$VLM_CLUSTER.sh (default tillicum). A profile only fills
# values the environment leaves unset, so any of them can be overridden per job, and
# this file exports them for the job and for Hydra's ${oc.env:...} interpolations:
#   VLM_CLUSTER      the profile name; write_provenance records it
#   VLM_SCRATCH      large scratch root for caches and runs
#   VLM_HF_HOME      Hugging Face cache, read offline (HF_HUB_OFFLINE=1)
#   VLM_RUNS_ROOT    parent directory of campaign output roots
#   VLM_CHECKPOINTS  root the Stage-1 checkpoints that Stage-2 configs load sit under
#   VLM_DATASETS     local training shards (encoder-recap-clean-v1, ...)
#   VLM_IMAGENET     ImageNet-1k root for Stage-1 and probes
#   VLM_BENCHMARKS   evaluation data (CAPEval, ...)
#   VLM_COCO1000     the COCO-1000 held-out caption set
#   VLM_VENV         the library env, built from uv.lock
#   VLM_EVAL_VENV    the tier-B benchmark env with lmms-eval (devtools/build_eval_venv.slurm)
#   VLM_MODULES      environment modules to load; empty loads none
#   VLM_MODULE_INIT  script that defines `module` when the batch shell lacks it
#   VLM_MODULE_PATH_INIT  script that sets MODULEPATH when the batch shell lacks it
#   VLM_WANDB_MODE   online when compute nodes reach api.wandb.ai, else offline
#   VLM_RECAP_WDS    optional: yiming/encoder-recap-clean-v1 streams the Stage-2 training
#                    data from Azure (with MSC_CONFIG's 8 MB cache lines) instead of
#                    reading $VLM_DATASETS/encoder-recap-clean-v1
#   VLM_LOCAL_CACHE  optional: worker-local disk (such as /tmp) for the compiled-helper
#                    caches and temporary files, one directory per job, when the shared
#                    scratch cannot load compiled helpers (devtools/worker_preflight.py)
# The profile also sets VLM_SBATCH_TRAIN, VLM_SBATCH_EVAL and VLM_SBATCH_API, the sbatch
# options of each job shape (account, partition, QoS, GPU type), which devtools/submit.sh
# reads in the submitting shell; they are not exported to jobs.
#
# vlm_load_modules
#   Loads VLM_MODULES (the CUDA toolkit: DeepSpeed's import probes nvcc).
# vlm_load_secrets [REQUIRED_VAR...]   (devtools/secrets.sh)
#   Exports the API keys from 1Password, or from $REPO/.env without a token.
# vlm_wandb_env <wandb_dir> <arm> [group]   (devtools/wandb_env.sh)
#   Names, groups and tags the run's W&B logging after the experiment and arm.

VLM_CLUSTER=${VLM_CLUSTER:-tillicum}
if [[ ! -f "$REPO/devtools/clusters/$VLM_CLUSTER.sh" ]]; then
  echo "no cluster profile devtools/clusters/$VLM_CLUSTER.sh; see docs/clusters/TEMPLATE.md" >&2
  exit 2
fi
# shellcheck source=/dev/null
source "$REPO/devtools/clusters/$VLM_CLUSTER.sh"
export VLM_CLUSTER VLM_SCRATCH VLM_HF_HOME VLM_RUNS_ROOT VLM_CHECKPOINTS VLM_DATASETS VLM_IMAGENET \
  VLM_BENCHMARKS VLM_COCO1000 VLM_VENV VLM_EVAL_VENV VLM_MODULES VLM_MODULE_INIT \
  VLM_MODULE_PATH_INIT VLM_WANDB_MODE
if [[ -n "${VLM_RECAP_WDS:-}" ]]; then
  export VLM_RECAP_WDS
  [[ "$VLM_RECAP_WDS" == /* ]] || export MSC_CONFIG=${MSC_CONFIG:-$REPO/src/vlm/data/msc_config_wds.yaml}
fi
# The multi-storage-client range cache (20-44 GB while streaming from Azure) goes to
# scratch, one per job, never the home directory; delete it once the job has ended.
export MSC_CACHE_DIR=${MSC_CACHE_DIR:-$VLM_SCRATCH/msc-cache/job-${SLURM_JOB_ID:-local}}
# Triton, Inductor and torch extensions load the helpers they compile from their caches,
# which worker NAS may refuse (the seed runner's Smoke 1), so a profile that sets
# VLM_LOCAL_CACHE moves them, CUDA's, XDG's and TMPDIR to one directory per job on that
# disk, overriding values inherited from the submitting shell; unset, nothing changes.
if [[ -n "${VLM_LOCAL_CACHE:-}" ]]; then
  export VLM_LOCAL_JOB_ROOT=$VLM_LOCAL_CACHE/small-vlm-jobs/job-${SLURM_JOB_ID:-${VLM_JOB_ID:-pid-$$}}
  export TORCH_EXTENSIONS_DIR=$VLM_LOCAL_JOB_ROOT/torch-extensions \
    TRITON_CACHE_DIR=$VLM_LOCAL_JOB_ROOT/triton TORCHINDUCTOR_CACHE_DIR=$VLM_LOCAL_JOB_ROOT/inductor \
    CUDA_CACHE_PATH=$VLM_LOCAL_JOB_ROOT/cuda XDG_CACHE_HOME=$VLM_LOCAL_JOB_ROOT/cache \
    TMPDIR=$VLM_LOCAL_JOB_ROOT/tmp
  export TMP=$TMPDIR TEMP=$TMPDIR
  mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
    "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$TMPDIR"
fi
# shellcheck source=devtools/secrets.sh
source "$REPO/devtools/secrets.sh"
# shellcheck source=devtools/wandb_env.sh
source "$REPO/devtools/wandb_env.sh"

vlm_load_modules() {
  [[ -n "${VLM_MODULES:-}" ]] || return 0
  # shellcheck source=/dev/null
  type module &>/dev/null || source "$VLM_MODULE_INIT"
  # shellcheck disable=SC2086 # VLM_MODULES is a space-separated list
  module load $VLM_MODULES 2>/dev/null && return 0
  # A batch shell inherits BASH_ENV from the scheduler, and on Tillicum that lmod
  # profile points MODULEPATH at the ADMIN module tree instead of the cluster's own,
  # so every module of VLM_MODULES is reported unknown although it exists. A login
  # shell never shows this, because /etc/profile.d ran first and set the real tree.
  # VLM_MODULE_PATH_INIT is that system profile: source it and load again. The retry
  # is not conditioned on an empty MODULEPATH, because the wrong tree is set, not none.
  [[ -r "${VLM_MODULE_PATH_INIT:-}" ]] || {
    # shellcheck disable=SC2086 # report lmod's own diagnosis, with nothing to retry
    module load $VLM_MODULES
    return
  }
  # That profile reads variables it never sets (FPATH), so nounset must not kill the job.
  local nounset=
  if [[ $- == *u* ]]; then
    nounset=1
    set +u
  fi
  # shellcheck source=/dev/null
  source "$VLM_MODULE_PATH_INIT"
  [[ -z "$nounset" ]] || set -u
  # shellcheck disable=SC2086 # VLM_MODULES is a space-separated list
  module load $VLM_MODULES
}
