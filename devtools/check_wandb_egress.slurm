#!/bin/bash
#SBATCH --job-name=wandb-egress
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/wandb-egress-%j.out
# Tells whether this cluster's compute nodes can reach W&B, which decides between online
# logging and offline logging plus `wandb sync` from the login node
# (docs/running-experiments.md#weights-and-biases). Needs no key and no GPU work; submit
# with the partition the training jobs use, e.g.
#   sbatch --partition=gpu-h200 --gres=gpu:h200:1 devtools/check_wandb_egress.slurm
# The last line is `wandb-egress: reachable` or `wandb-egress: unreachable`.
set -uo pipefail

echo "host=$(hostname) partition=${SLURM_JOB_PARTITION:-?} job=${SLURM_JOB_ID:-local}"
reachable=0
for url in https://api.wandb.ai/healthz https://api.wandb.ai/ https://wandb.ai/; do
  # Any HTTP status, even 401 or 404, proves the TCP and TLS path works.
  if out="$(curl -sS -o /dev/null --max-time 20 -w '%{http_code} %{time_total}s' "$url" 2>&1)"; then
    echo "$url -> HTTP $out"
    reachable=1
  else
    echo "$url -> failed: $out"
  fi
done
if ((reachable)); then
  echo "wandb-egress: reachable"
else
  echo "wandb-egress: unreachable"
fi
