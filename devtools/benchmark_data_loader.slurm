#!/usr/bin/env bash
#SBATCH --job-name=data-loader-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
# Measures the Stage-2 data pipeline's sustained samples/s per rank
# (devtools/benchmark_data_loader.py), to compare with what training consumes
# (docs/clusters/data.md). It needs no GPU. By default it runs one rank of a 4-GPU job
# with the config's 8 loader workers on that rank's 8 CPUs (a 4-GPU job gets 32), which
# fits Tillicum's debug QoS; RANKS=4 with --cpus-per-task=32 under the normal QoS runs the
# whole node, sharing its network link as training does. Submit it on the training nodes
# without a GPU, and pass Hydra overrides after it:
#   devtools/submit.sh train --gpus=0 --cpus-per-task=8 --mem=64G --qos=debug --time=00:30:00 \
#     devtools/benchmark_data_loader.slurm
# reads the encoder-recap data the profile names: the local copy, or the Azure stream with
# VLM_RECAP_WDS=yiming/encoder-recap-clean-v1 (which also selects msc_config_wds.yaml). RANKS, WORLD_SIZE, DURATION and WARMUP
# (seconds) and CONFIG are read from the environment.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
CONFIG=${CONFIG:-exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full}
vlm_load_secrets
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src" HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} cpus=${SLURM_CPUS_PER_TASK:-?} cluster=$VLM_CLUSTER commit=$(git -C "$REPO" rev-parse HEAD)"
cd "$REPO"
python devtools/benchmark_data_loader.py --ranks "${RANKS:-1}" --world-size "${WORLD_SIZE:-4}" \
  --duration "${DURATION:-600}" --warmup "${WARMUP:-240}" -cn "$CONFIG" "$@"
