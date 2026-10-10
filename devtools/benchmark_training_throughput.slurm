#!/usr/bin/env bash
#SBATCH --job-name=throughput-bench
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/throughput-benchmarks/logs/%j.out
# Time (and optionally profile) real Stage-2 training steps with the precision-
# control semantics: the full 22667-step schedule horizon, stopped after STEPS
# optimizer steps by VLM_SEGMENT_STEPS. Trailing arguments are Hydra overrides,
# e.g. the trainer throughput flags (docs/training-throughput.md).
#
#   REPO=$PWD sbatch devtools/benchmark_training_throughput.slurm <name> <steps> [overrides...]
#   REPO=$PWD BENCH_PROFILE=28:33 sbatch --gpus=h200:1 --cpus-per-task=8 --mem=125G \
#     devtools/benchmark_training_throughput.slurm profile 40
#
# CONFIG (default: the precision-control control arm), PRECISION (fp32 or
# bf16_legacy), MILESTONES (default []) and KEEP_CKPT=1 (keep the final
# checkpoint) are read from the environment. The code is copied into the run
# directory first, so editing the checkout cannot leak into a queued job.
set -euo pipefail
NAME=${1:?benchmark name}
STEPS=${2:?optimizer steps}
shift 2
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/throughput-benchmarks
CONFIG=${CONFIG:-exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full}
PRECISION=${PRECISION:-fp32}
RUN="$ROOT/$NAME-$SLURM_JOB_ID"
OUT="$RUN/out"
CODE="$RUN/code"
mkdir -p "$OUT" "$CODE" "$ROOT/logs" "$ROOT/cache"
rsync -a --exclude __pycache__ "$REPO/src" "$REPO/devtools" "$CODE/"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
VLM_VENV=${VLM_VENV:-/gpfs/scrubbed/jiawei/venvs/small-vlm-t214}
source "$VLM_VENV/bin/activate"
source "$CODE/devtools/launcher_provenance.sh"
write_provenance "$RUN"
export PYTHONPATH="$CODE/src:$CODE/devtools" HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
# The throughput flags compile kernels; keep their caches off the home quota.
export TRITON_CACHE_DIR="$ROOT/cache/triton" TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor"
# The recap shards are local; the MSC config only needs these to interpolate
# (the code copy has no .env to derive them from).
export AZURE_BLOB_ENDPOINT=${AZURE_BLOB_ENDPOINT:-https://local-benchmark.invalid}
export AZURE_STORAGE_CONNECTION_STRING=${AZURE_STORAGE_CONNECTION_STRING:-AccountName=local-benchmark;AccountKey=bG9jYWw=}
export WANDB_MODE=offline WANDB_DIR="$OUT" WANDB_PROJECT=small-vlm
export VLM_SEGMENT_STEPS=$STEPS BENCH_OUT=${BENCH_OUT:-$RUN/profile}
cd "$CODE"
torchrun --standalone --nproc_per_node="$(python -c "import torch; print(torch.cuda.device_count())")" \
  devtools/benchmark_training_throughput.py \
  --parameter-storage "$PRECISION" -cn "$CONFIG" \
  trainer.output_dir="$OUT" trainer.run_name="throughput-$NAME" \
  trainer.max_steps=22667 trainer.save_steps=100000 "trainer.milestone_save_steps=${MILESTONES:-[]}" \
  trainer.save_total_limit=3 hydra.run.dir="$OUT/hydra" "$@"
if [ "${KEEP_CKPT:-0}" != "1" ]; then rm -rf "$OUT"/checkpoint-*; fi
