#!/usr/bin/env bash
# Submit a launcher with the cluster profile's Slurm options for one job shape:
#
#   devtools/submit.sh <train|eval|api|slice> [sbatch options...] <launcher.slurm> [launcher args...]
#   devtools/submit.sh eval [sbatch options...] --wrap "<command>"
#
# The launchers' #SBATCH lines hold only cluster-neutral resources (GPU count, CPUs,
# memory, time); the account, partition, QoS, GPU type and log path come from here:
#
#   sbatch $VLM_SBATCH_<SHAPE> --output=$VLM_LOG_DIR/%x-%j.out [sbatch options...] <launcher> ...
#
# with VLM_SBATCH_* from devtools/clusters/$VLM_CLUSTER.sh, VLM_LOG_DIR defaulting to
# $VLM_RUNS_ROOT/logs (created here, since Slurm does not create it), and REPO exported
# as this checkout so the job imports this checkout's code. Options given here come after
# the profile's, so they win (e.g. --qos=debug --time=00:30:00, or --output=<file>).
# --test-only passes through to validate the request without queueing it.
#
# The `slice` shape is for jobs that size themselves (devtools/campaign.py: 4, 8 or 16 GPUs
# on one or two nodes): VLM_SBATCH_SLICE, or else VLM_SBATCH_TRAIN without its GPU, CPU,
# memory, node and task counts, so only the account, partition and QoS come from the profile.
set -euo pipefail
usage="usage: devtools/submit.sh <train|eval|api|slice> [sbatch options...] <launcher.slurm> [args...]"
SHAPE=${1:?$usage}
shift
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export REPO
# The job sets its own per-job cache directory unless the caller chose one.
[[ -n "${MSC_CACHE_DIR:-}" ]] || UNSET_MSC_CACHE_DIR=1
# shellcheck source=devtools/cluster_env.sh
source "$REPO/devtools/cluster_env.sh"
[[ -z "${UNSET_MSC_CACHE_DIR:-}" ]] || unset MSC_CACHE_DIR
case "$SHAPE" in
  train) OPTIONS=${VLM_SBATCH_TRAIN:?} ;;
  eval) OPTIONS=${VLM_SBATCH_EVAL:?} ;;
  api) OPTIONS=${VLM_SBATCH_API:?} ;;
  slice)
    if [[ -n "${VLM_SBATCH_SLICE:-}" ]]; then
      OPTIONS=$VLM_SBATCH_SLICE
    else
      OPTIONS=""
      # shellcheck disable=SC2086 # the profile's option string is a space-separated list
      for option in ${VLM_SBATCH_TRAIN:?}; do
        case "$option" in
          --gpus* | --gres* | --gpus-per-node* | --cpus-per-task* | --mem* | --nodes* | --ntasks*) ;;
          *) OPTIONS="$OPTIONS $option" ;;
        esac
      done
    fi
    ;;
  *)
    echo "$usage" >&2
    exit 2
    ;;
esac
LOG_DIR=${VLM_LOG_DIR:-$VLM_RUNS_ROOT/logs}
# Not named OUTPUT: launchers such as paper_heldout_eval.slurm read an exported OUTPUT.
LOG_OPTION=(--output="$LOG_DIR/%x-%j.out")
# Only the sbatch options before the launcher (or --wrap) can name the log file.
for arg in "$@"; do
  case "$arg" in
    --output=* | -o*) LOG_OPTION=() ;;
    --wrap | --wrap=* | *.slurm) break ;;
  esac
done
[[ ${#LOG_OPTION[@]} -eq 0 ]] || mkdir -p "$LOG_DIR"
# shellcheck disable=SC2086 # the profile's option string is a space-separated list
set -- $OPTIONS "${LOG_OPTION[@]}" "$@"
echo "REPO=$REPO VLM_CLUSTER=$VLM_CLUSTER VLM_RUNNER=${VLM_RUNNER:-} sbatch $*" >&2
exec sbatch "$@"
