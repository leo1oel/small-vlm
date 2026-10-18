#!/usr/bin/env bash
#SBATCH --job-name=cluster-facts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
# Records the hardware and scheduler facts the campaign plan assumes about a training
# cluster, and checks each against the assumption (docs/clusters/validation.md, step 1):
#   GPU model and memory (at least 80 GB), GPUs per node (8, so 4- and 8-GPU slices stay
#   in one node), NVLink between a node's GPUs, an InfiniBand or RoCE fabric for 16-GPU
#   slices, a wall limit of at least 24 hours, and at least 1 TB free under VLM_SCRATCH.
# Egress to Azure and Azure OpenAI is check_egress.slurm's, and bandwidth to Azure the
# `azure` step of benchmark_streaming_sources.slurm's. Submit it on the training nodes:
#   devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=8G --time=00:10:00 \
#     devtools/cluster_facts.slurm
# Every check prints `assumption <name>: ok|STOP|unknown (<fact>)`; the log ends with
# `cluster-facts: ok` or `cluster-facts: STOP (<names>)`, and a STOP or unknown means
# stopping before Phase 1 to report the fact to the captain.
set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
node=$(hostname -s)
partition=${SLURM_JOB_PARTITION:-}
echo "cluster=$VLM_CLUSTER host=$node partition=${partition:-?} job=${SLURM_JOB_ID:-local}"
stops=()
check() { # check <name> <ok|STOP|unknown> <fact>
  echo "assumption $1: $2 ($3)"
  [[ "$2" == ok ]] || stops+=("$1")
}

echo "== GPU"
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
echo "${gpu:-no GPU visible}"
mem_mib=$(echo "$gpu" | awk -F', ' '{print int($2)}')
if [[ -z "$gpu" ]]; then
  check gpu-memory unknown "no GPU visible"
elif ((mem_mib >= 79000)); then
  check gpu-memory ok "$gpu MiB"
else
  check gpu-memory STOP "$gpu MiB; below 80 GB the plan's 4B and 8B budgets grow by about 1.5x"
fi

echo "== GPUs per node (Slurm)"
node_info=$(scontrol show node "$node" 2>/dev/null | grep -oE "(Gres|CfgTRES)=[^ ]+" | tr '\n' ' ')
echo "${node_info:-scontrol shows no node record}"
per_node=$(echo "$node_info" | grep -oE "gres/gpu=[0-9]+" | head -1 | cut -d= -f2)
[[ -n "$per_node" ]] || per_node=$(echo "$node_info" | grep -oE "gpu(:[A-Za-z0-9_.-]+)?:[0-9]+" | head -1 | awk -F: '{print $NF}')
if [[ -z "$per_node" ]]; then
  check gpus-per-node unknown "$node_info"
elif ((per_node >= 8)); then
  check gpus-per-node ok "$per_node"
else
  check gpus-per-node STOP "$per_node; 8-GPU slices would span nodes"
fi

echo "== NVLink (this job's GPU)"
nvlink=$(nvidia-smi nvlink --status 2>/dev/null)
echo "${nvlink:-no NVLink status}" | head -20
nvidia-smi topo -m 2>/dev/null | head -20
links=$(echo "$nvlink" | grep -cE "Link [0-9]+: [0-9.]+ GB/s")
if ((links > 0)); then
  check nvlink ok "$links active links on GPU 0"
else
  check nvlink STOP "no active NVLink on GPU 0; 4- and 8-GPU slices would talk over PCIe"
fi

echo "== inter-node fabric"
fabric=""
for port in /sys/class/infiniband/*/ports/*; do
  [[ -e "$port/state" ]] || continue
  line="$(basename "$(dirname "$(dirname "$port")")")/$(basename "$port") $(cat "$port/link_layer" 2>/dev/null) $(cat "$port/rate" 2>/dev/null) $(cat "$port/state" 2>/dev/null)"
  echo "$line"
  [[ "$line" == *ACTIVE* ]] && fabric="${fabric:+$fabric; }$line"
done
if [[ -n "$fabric" ]]; then
  check fabric-16gpu ok "$fabric"
else
  check fabric-16gpu STOP "no active InfiniBand/RoCE port; 16-GPU slices would cross nodes over TCP"
fi

echo "== wall limit"
part_line=$(scontrol show partition "$partition" 2>/dev/null | grep -oE "MaxTime=[^ ]+|DefaultTime=[^ ]+|QoS=[^ ]+" | tr '\n' ' ')
echo "partition $partition: ${part_line:-unknown}"
qos_line=$(sacctmgr -n -P show qos format=Name,MaxWall 2>/dev/null | tr '\n' ' ')
echo "QoS max wall: ${qos_line:-unknown}"
max_time=$(echo "$part_line" | grep -oE "MaxTime=[^ ]+" | cut -d= -f2)
case "$max_time" in
  UNLIMITED | INFINITE) check wall-limit ok "partition MaxTime=$max_time; QoS limits: $qos_line" ;;
  "") check wall-limit unknown "no partition MaxTime" ;;
  *)
    days=0 clock=$max_time
    [[ "$clock" == *-* ]] && days=${clock%%-*} clock=${clock#*-}
    hours=$((10#${clock%%:*} + 24 * days))
    if ((hours >= 24)); then
      check wall-limit ok "partition MaxTime=$max_time"
    else
      check wall-limit STOP "partition MaxTime=$max_time; the plan resumes 24 h jobs"
    fi
    ;;
esac

echo "== scratch"
df -h "$VLM_SCRATCH" "${TMPDIR:-/tmp}" 2>/dev/null
free_kib=$(df -Pk "$VLM_SCRATCH" 2>/dev/null | awk 'NR==2 {print $4}')
if [[ -z "$free_kib" ]]; then
  check scratch unknown "df cannot read $VLM_SCRATCH"
elif ((free_kib >= 1000000000)); then
  check scratch ok "$((free_kib / 1000000000)) TB free in $VLM_SCRATCH"
else
  check scratch STOP "$((free_kib / 1000000)) GB free in $VLM_SCRATCH, below 1 TB"
fi

if ((${#stops[@]})); then
  echo "cluster-facts: STOP (${stops[*]})"
else
  echo "cluster-facts: ok"
fi
