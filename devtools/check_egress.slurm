#!/bin/bash
#SBATCH --job-name=egress
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/egress-%j.out
# Tells whether this cluster's compute nodes reach the three services a run talks to:
# W&B (online logging, else offline logging plus an upload from the login node, see
# docs/running-experiments.md#weights-and-biases), the Azure blob (streaming
# msc://azure/... data) and Azure OpenAI (the CAPEval judge). The Azure endpoints come
# from the runner secrets (vlm_load_secrets); only their HTTP status is printed, never the
# SAS query or a key. Needs no GPU work; submit with the partition the jobs use, e.g.
#   REPO=$PWD sbatch --partition=gpu-h200 --gres=gpu:h200:1 devtools/check_egress.slurm
# It ends with one `<service>-egress: reachable|unreachable|skipped` line per service.
set -uo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
vlm_load_secrets || true

echo "host=$(hostname) cluster=$VLM_CLUSTER partition=${SLURM_JOB_PARTITION:-?} job=${SLURM_JOB_ID:-local}"
summary=()
# probe <service> <label> <url>...: any HTTP status, even 401 or 404, proves the TCP and
# TLS path works. A non-empty <label> stands in for the URL in the output.
probe() {
  local service="$1" label="$2" url name out reachable=unreachable
  shift 2
  for url in "$@"; do
    name="${label:-$url}"
    if out="$(curl -sS -o /dev/null --max-time 20 -w '%{http_code} %{time_total}s' "$url" 2>&1)"; then
      echo "$name -> HTTP $out"
      reachable=reachable
    else
      echo "$name -> failed: ${out//"$url"/<$name>}"
    fi
  done
  summary+=("$service-egress: $reachable")
}

probe wandb "" https://api.wandb.ai/healthz https://api.wandb.ai/ https://wandb.ai/
if [[ -n "${AZURE_SAS_TOKEN:-}" ]]; then
  blob="${AZURE_SAS_TOKEN%%\?*}"
  probe azure-blob "the AZURE_SAS_TOKEN endpoint" "${blob%/}/"
else
  summary+=("azure-blob-egress: skipped (no AZURE_SAS_TOKEN)")
fi
if [[ -n "${AZURE_OPENAI_ENDPOINT:-}" ]]; then
  probe azure-openai "AZURE_OPENAI_ENDPOINT" "${AZURE_OPENAI_ENDPOINT%/}/"
else
  summary+=("azure-openai-egress: skipped (no AZURE_OPENAI_ENDPOINT)")
fi
printf '%s\n' "${summary[@]}"
