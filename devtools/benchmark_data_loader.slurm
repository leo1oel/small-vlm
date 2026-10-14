#!/usr/bin/env bash
#SBATCH --job-name=data-loader-bench
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/data-loader-bench-%j.out
# Measures the Stage-2 data pipeline's sustained samples/s per rank
# (devtools/benchmark_data_loader.py), to compare with what training consumes
# (docs/clusters/data.md). It needs no GPU. By default it runs one rank of a 4-GPU job
# with the config's 8 loader workers on that rank's 8 CPUs (a 4-GPU job gets 32), which
# fits Tillicum's debug QoS; RANKS=4 with --cpus-per-task=32 under --qos=normal runs the
# whole node, sharing its network link as training does. Trailing arguments are Hydra
# overrides; stream from Azure with
#   REPO=$PWD sbatch devtools/benchmark_data_loader.slurm dataset.wds_path=yiming/encoder-recap-clean-v1
# and read the local copy with no override. RANKS, WORLD_SIZE, DURATION and WARMUP
# (seconds) and CONFIG are read from the environment.
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
CONFIG=${CONFIG:-exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full}
vlm_load_secrets
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src" HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
# The MSC range cache lives on scratch, one per job, as in training.
export MSC_CACHE_DIR=${MSC_CACHE_DIR:-$VLM_SCRATCH/msc-cache/data-loader-bench-${SLURM_JOB_ID:-local}}
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} cpus=${SLURM_CPUS_PER_TASK:-?} cluster=$VLM_CLUSTER commit=$(git -C "$REPO" rev-parse HEAD)"
cd "$REPO"
python devtools/benchmark_data_loader.py --ranks "${RANKS:-1}" --world-size "${WORLD_SIZE:-4}" \
  --duration "${DURATION:-600}" --warmup "${WARMUP:-240}" -cn "$CONFIG" "$@"
