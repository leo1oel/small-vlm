#!/usr/bin/env bash
#SBATCH --job-name=worker-preflight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
# Checks, on a worker of the job shape it runs in, that scratch, the runs root and the
# caches support what the jobs do there: flock (the MSC cache), an atomic mkdir lock, and
# loading a compiled helper (Triton, Inductor and torch-extension caches, TMPDIR). Run it
# once per job shape before the first smoke; a login-node probe does not see worker mounts:
#   devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=2G devtools/worker_preflight.slurm
#   devtools/submit.sh api devtools/worker_preflight.slurm
# A runner without sbatch runs this file with bash inside one of its jobs. The log ends with
# `worker-preflight: ok`, or `worker-preflight: STOP (...)` and exit 1; on a STOP about a
# cache, set VLM_LOCAL_CACHE in the profile (docs/clusters/TEMPLATE.md) and run it again.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
OUT=${PREFLIGHT_OUT:-$VLM_RUNS_ROOT/worker-preflight/job-${SLURM_JOB_ID:-${VLM_JOB_ID:-local}}.json}
echo "node=$(hostname) job=${SLURM_JOB_ID:-${VLM_JOB_ID:-local}} start=$(date --iso-8601=seconds)"
python devtools/worker_preflight.py --out "$OUT"
