#!/usr/bin/env bash
#SBATCH --job-name=campaign-preflight
#SBATCH --time=00:30:00
# Checks the cluster against the hardware the training campaign assumes (design report
# section 5.2): GPU model and memory, GPUs per node, the interconnect of a 16-GPU slice
# (an NCCL all-reduce across its nodes), the wall limit, egress to the Azure blob and
# Azure OpenAI, scratch capacity and the torch/CUDA stack. Submit it on the 16-GPU slice:
#   devtools/campaign.py preflight
# It ends with `campaign-preflight: ok`, or `campaign-preflight: STOP (...)` and exit 1
# when the cluster differs from the plan; then stop and report before any Phase-1a run.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
source "$REPO/devtools/torchrun_slurm.sh"
OUT=${PREFLIGHT_OUT:-$VLM_RUNS_ROOT/campaign-preflight/job-${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
cd "$REPO"
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools"
# The tighter of the partition's MaxTime and the QoS's MaxWall bounds one job.
partition_max=$(scontrol show partition "${SLURM_JOB_PARTITION:-}" 2>/dev/null | sed -n 's/.*MaxTime=\([^ ]*\).*/\1/p' | head -1)
qos_max=$(sacctmgr -n -P show qos "${SLURM_JOB_QOS:-normal}" format=MaxWall 2>/dev/null | head -1)
WALL=${qos_max:-$partition_max}
if [[ -n "$qos_max" && -n "$partition_max" && "$partition_max" != UNLIMITED ]]; then
  WALL=$(python - "$qos_max" "$partition_max" <<'EOF'
import sys
from campaign_preflight import _wall_hours
print(min(sys.argv[1:], key=_wall_hours))
EOF
  )
fi
export VLM_NODE_GRES
VLM_NODE_GRES=$(scontrol show node "$(hostname -s)" 2>/dev/null | sed -n 's/.*Gres=\([^ ]*\).*/\1/p' | head -1)
bash "$REPO/devtools/check_egress.slurm" | tee "$OUT/egress.log"
python devtools/campaign_preflight.py job-facts "$OUT" --scratch "$VLM_SCRATCH" \
  --egress-log "$OUT/egress.log" --wall-limit "${WALL:-}"
NPROC=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
NPROC=${NPROC##*:}
vlm_torchrun "$NPROC" devtools/campaign_preflight.py facts "$OUT"
python devtools/campaign_preflight.py check "$OUT/preflight.json" | tee "$OUT/check.txt"
