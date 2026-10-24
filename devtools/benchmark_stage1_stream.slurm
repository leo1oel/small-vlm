#!/usr/bin/env bash
#SBATCH --job-name=stage1-stream
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:55:00
# The streamed Stage-1 mixture for one rank of the 4-GPU Stage-1 slice, no GPU
# (devtools/benchmark_stage1_stream.py): `sources` streams each Hugging Face source alone
# for SOURCE_DURATION seconds (default 120), `mix` the whole mixture for DURATION seconds
# (default 900) and then resumes it from its saved state. Submit it on a training node
# with the CPUs one GPU of the slice gets:
#   devtools/submit.sh train --gpus=0 --cpus-per-task=8 --mem=48G --qos=<short QoS> \
#     --time=00:55:00 devtools/benchmark_stage1_stream.slurm [sources] [mix]
# Results go to $VLM_RUNS_ROOT/stage1-stream/<job>/ (mix-results.json has the verdict).
# BENCH_ARGS passes more options to every step, e.g. BENCH_ARGS='--only websight' to
# measure one source alone, or '--override dataset.stream_sources.websight.workers=1'.
# Export HF_TOKEN (or HF_TOKEN_PATH) before submitting: authenticated Hub requests get
# higher rate limits, and a streamed ImageNet needs a token that accepted its terms.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
STEPS=("$@")
[ ${#STEPS[@]} -gt 0 ] || STEPS=(sources mix)
RUN=$VLM_RUNS_ROOT/stage1-stream/${SLURM_JOB_ID:-local}
mkdir -p "$RUN"
source "$VLM_VENV/bin/activate"
export HF_HOME="$VLM_HF_HOME" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export HF_DATASETS_CACHE="$RUN/hf-datasets-cache"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} cpus=${SLURM_CPUS_PER_TASK:-?} cluster=$VLM_CLUSTER commit=$(git -C "$REPO" rev-parse HEAD) steps=${STEPS[*]}"
cd "$REPO"
for step in "${STEPS[@]}"; do
  case "$step" in
    sources) duration=${SOURCE_DURATION:-120} ;;
    mix) duration=${DURATION:-900} ;;
    *) echo "unknown step $step (sources, mix)" >&2; exit 2 ;;
  esac
  PYTHONPATH="$REPO/src:$REPO/devtools" python devtools/benchmark_stage1_stream.py "$step" \
    --duration "$duration" --out "$RUN" ${BENCH_ARGS:-}
done
