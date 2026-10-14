#!/usr/bin/env bash
#SBATCH --job-name=streaming-sources
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Hugging Face streaming vs Azure for one Stage-2 rank, no GPU (docs/clusters/validation.md):
#   azure       devtools/benchmark_data_loader.py streaming encoder-recap-clean-v1 from Azure
#               with the 8 MB-line MSC config, one rank of a 4-GPU job, its 8 workers
#   throughput  devtools/benchmark_hf_streaming.py: HF `datasets` streaming of LLaVA-ReCap-CC12M
#               through a StatefulDataLoader with 8 workers, with Hub request and 429 counts
#   resume      exact-resume test, 2 ranks x 2 workers, with and without .shuffle()
#   split       bytes per kept sample for rank 0 of 4, 8 and 16 ranks on the 943 files
# Submit it on the training nodes without a GPU:
#   devtools/submit.sh train --gpus=0 --cpus-per-task=8 --mem=64G --qos=<short QoS> \
#     --time=01:00:00 devtools/benchmark_streaming_sources.slurm [steps...]
# The default runs every step (about 45 minutes); name steps to run a subset. DURATION is
# the seconds each throughput measurement runs (default 600), HALF the samples per resume
# half (default 5000). Results go to $VLM_RUNS_ROOT/streaming-sources/<job>/.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
STEPS=("$@")
[ ${#STEPS[@]} -gt 0 ] || STEPS=(azure throughput resume split)
RUN=$VLM_RUNS_ROOT/streaming-sources/${SLURM_JOB_ID:-local}
mkdir -p "$RUN"
vlm_load_secrets
source "$VLM_VENV/bin/activate"
export HF_HOME="$VLM_HF_HOME" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
# The streamed parquet goes through the datasets cache only for metadata; keep it per job.
export HF_DATASETS_CACHE="$RUN/hf-datasets-cache"
# torchdata's StatefulDataLoader is not part of the training env; install it next to the run.
PYLIB=$VLM_SCRATCH/pylib-torchdata-0.11.0
[ -d "$PYLIB/torchdata" ] || uv pip install --python "$VLM_VENV/bin/python" --target "$PYLIB" --no-deps torchdata==0.11.0
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} cpus=${SLURM_CPUS_PER_TASK:-?} cluster=$VLM_CLUSTER commit=$(git -C "$REPO" rev-parse HEAD) steps=${STEPS[*]}"
cd "$REPO"
HF_STEPS=()
for step in "${STEPS[@]}"; do
  case "$step" in
    azure)
      # As docs/clusters/data.md measured it: one rank, 8 workers, 8 MB cache lines.
      PYTHONPATH="$REPO/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        MSC_CONFIG="$REPO/src/vlm/data/msc_config_wds.yaml" MSC_CACHE_DIR="$RUN/msc-cache" \
        python devtools/benchmark_data_loader.py --ranks 1 --world-size 4 \
        --duration "${DURATION:-600}" --warmup 240 \
        -cn exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full \
        dataset.wds_path=yiming/encoder-recap-clean-v1 | tee "$RUN/azure.jsonl"
      rm -rf "$RUN/msc-cache"
      ;;
    throughput | resume | split) HF_STEPS+=("$step") ;;
    *) echo "unknown step $step" >&2; exit 2 ;;
  esac
done
if [ ${#HF_STEPS[@]} -gt 0 ]; then
  PYTHONPATH="$REPO/src:$PYLIB" python devtools/benchmark_hf_streaming.py "${HF_STEPS[@]}" \
    --duration "${DURATION:-600}" --half "${HALF:-5000}" --out "$RUN" | tee "$RUN/hf.jsonl"
fi
rm -rf "$HF_DATASETS_CACHE"
