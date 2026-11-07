#!/usr/bin/env bash
#SBATCH --job-name=tier-a
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=08:00:00
# The GPU half of the campaign's tier-A evaluation of one checkpoint (docs/evaluation-
# harnesses.md#tier-a); devtools/eval_tier_a.sh submits it with the judge and the summary,
# so run that rather than this file:
#   devtools/submit.sh eval devtools/eval_tier_a.slurm <checkpoint> <output dir> <part>
# <part> is one of
#   scores     COCO-1000 caption-token NLL (coco1000.json), ReCap-256 image use
#              (recap256.jsonl), the likelihood suite (likelihood/: POPE statements,
#              SugarCrepe, zero-shot ImageNet-100), geometry (geometry.json) and the
#              ImageNet-100 nearest-centroid probe (centroid_probe.json)
#   captions   CAPEval captions at MAX_NEW_TOKENS (default 2048; MATH SDPA, greedy) and
#              their cap and looping counts (capeval-caption-stats.json)
#   milestone  the cheap subset for training milestones: COCO-1000, ReCap-256, the
#              centroid probe, and the per-layer attention and dispersion of geometry on
#              the first 256 COCO-1000 pairs
#   centroid   only the centroid probe, with each validation image's hit per layer
#              (centroid_correct.json) for geometry_stats.py; an ARM-E tower adds its
#              own layers (the prior-retention probe, experiments/*-prior-retention-probe)
# LIMIT=<n> runs every measurement on n items, for a smoke run. RECAP256 overrides where
# the ReCap-256 set lives ($VLM_BENCHMARKS/evalset-recap256, docs/clusters/data.md).
# SELF_DISTILL_PATH=two_pass evaluates a self-distilled (Arm S) checkpoint's two-pass path
# in every benchmark (COCO-1000, ReCap-256, the likelihood suite, CAPEval captions) and
# skips geometry and the centroid probe, which read the first pass's image rows the
# single-pass run already measured; unset (or single) leaves every command unchanged.
# Every measurement runs VLM_EVAL_WORKERS model processes on the GPU (devtools/
# eval_workers.py), each item still alone, so the outputs do not depend on the count: by
# default one per CPU of the job, as many as the GPU and host memory hold. A one-CPU MIG
# slice keeps one; a full GPU with 8 CPUs runs 8 (docs/evaluation-harnesses.md#tier-a).
# With more than one, the job starts its own CUDA MPS daemon (node-local, stopped when the
# job ends) so the workers' kernels run side by side instead of taking turns;
# VLM_EVAL_MPS=0 skips it, as does a node without nvidia-cuda-mps-control.
set -euo pipefail
CHECKPOINT=${1:?checkpoint}
OUTPUT_DIR=${2:?output dir}
PART=${3:?part: scores, captions or milestone}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false
RECAP256=${RECAP256:-$VLM_BENCHMARKS/evalset-recap256}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-2048}
LIMIT_ARGS=()
[[ -z "${LIMIT:-}" ]] || LIMIT_ARGS=(--limit "$LIMIT")
PATH_ARGS=()
TWO_PASS=""
case "${SELF_DISTILL_PATH:-single}" in
  single) ;;
  two_pass) PATH_ARGS=(--self-distill-path two_pass); TWO_PASS=1 ;;
  *) echo "SELF_DISTILL_PATH must be single or two_pass, got $SELF_DISTILL_PATH" >&2; exit 2 ;;
esac
if [[ -z "${VLM_EVAL_WORKERS:-}" ]]; then
  # A worker holds the weights (at most the fp32 files' size, for ReCap-256) plus about
  # 2 GB of CUDA context and activations on the GPU, and about 3 GB more on the host.
  weights_mib=$(du -cm "$CHECKPOINT"/*.safetensors | tail -1 | cut -f1)
  gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  host_mib=${SLURM_MEM_PER_NODE:-$(( ${SLURM_MEM_PER_CPU:-30720} * ${SLURM_CPUS_PER_TASK:-1} ))}
  VLM_EVAL_WORKERS=${SLURM_CPUS_PER_TASK:-1}
  for cap in $(( gpu_mib / (weights_mib + 2048) )) $(( host_mib / (weights_mib + 3072) )); do
    (( cap < VLM_EVAL_WORKERS )) && VLM_EVAL_WORKERS=$cap
  done
  (( VLM_EVAL_WORKERS >= 1 )) || VLM_EVAL_WORKERS=1
fi
export VLM_EVAL_WORKERS
echo "[tier-a] $VLM_EVAL_WORKERS worker process(es) per measurement"
if (( VLM_EVAL_WORKERS > 1 )) && [[ "${VLM_EVAL_MPS:-1}" != 0 ]] \
  && command -v nvidia-cuda-mps-control > /dev/null && [[ -z "${CUDA_MPS_PIPE_DIRECTORY:-}" ]]; then
  MPS_DIR=$(mktemp -d "${TMPDIR:-/tmp}/tier-a-mps.XXXXXX")
  export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then
    trap 'echo quit | nvidia-cuda-mps-control; rm -rf "$MPS_DIR"' EXIT
    echo "[tier-a] CUDA MPS daemon started for the workers"
  else
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    echo "[tier-a] CUDA MPS unavailable; the workers take turns on the GPU"
  fi
fi
mkdir -p "$OUTPUT_DIR"
sha256sum "$CHECKPOINT"/*.safetensors "$CHECKPOINT"/*config.json > "$OUTPUT_DIR/checkpoint-sha256.txt"
source devtools/launcher_provenance.sh
write_provenance "$OUTPUT_DIR"

timed() {
  local name=$1
  shift
  local start=$SECONDS
  echo "[tier-a] $name start $(date --iso-8601=seconds)"
  "$@"
  echo "[tier-a] $name done in $((SECONDS - start)) s"
  printf '%s\t%s\n' "$name" "$((SECONDS - start))" >> "$OUTPUT_DIR/timings-$PART.tsv"
}

coco1000() {
  timed coco1000 python -u devtools/paper_heldout_score.py "$CHECKPOINT" "$VLM_COCO1000" \
    "$OUTPUT_DIR/coco1000.json" --allow-unverified-overlap "${LIMIT_ARGS[@]}" "${PATH_ARGS[@]}"
}

recap256() {
  # fp32 scoring, as the read-shock scout measured image use; resumes after the rows
  # already in the file.
  timed recap256 env VLM_DISABLE_CUDNN_SDPA=1 python -u devtools/read_shock_score.py \
    --checkpoint "$CHECKPOINT" --eval-dir "$RECAP256" --output "$OUTPUT_DIR/recap256.jsonl" \
    "${LIMIT_ARGS[@]}" "${PATH_ARGS[@]}"
}

case "$PART" in
  scores)
    coco1000
    recap256
    timed likelihood python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR/likelihood" "${LIMIT_ARGS[@]}" "${PATH_ARGS[@]}"
    if [[ -n "$TWO_PASS" ]]; then
      echo "[tier-a] two-pass path: geometry and the centroid probe skipped"
    else
      timed geometry python -u devtools/geometry_eval.py --checkpoint "$CHECKPOINT" \
        --output-dir "$OUTPUT_DIR" --tasks geometry,centroid "${LIMIT_ARGS[@]}"
    fi
    ;;
  captions)
    # All captions use the MATH backend and the original full-caption protocol.
    timed capeval-captions python -u -c 'import runpy, torch
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    runpy.run_path("devtools/eval_capeval_caption.py", run_name="__main__")' \
      --checkpoint "$CHECKPOINT" \
      --images-dir "$VLM_BENCHMARKS/CAPEval/data/image" \
      --checklist-jsonl "$VLM_BENCHMARKS/CAPEval/data/checklist.jsonl" \
      --output "$OUTPUT_DIR/capeval-captions.json" --max-new-tokens "$MAX_NEW_TOKENS" \
      "${LIMIT_ARGS[@]}" "${PATH_ARGS[@]}"
    timed caption-stats python -u devtools/eval_stats.py caption-stats \
      "$OUTPUT_DIR/capeval-captions.json" --checkpoint "$CHECKPOINT" \
      --max-new-tokens "$MAX_NEW_TOKENS" --output "$OUTPUT_DIR/capeval-caption-stats.json"
    ;;
  milestone)
    coco1000
    recap256
    if [[ -n "$TWO_PASS" ]]; then
      echo "[tier-a] two-pass path: geometry and the centroid probe skipped"
      echo "[tier-a] $PART finished $(date --iso-8601=seconds)"
      exit 0
    fi
    MILESTONE_LIMIT=${LIMIT:-256}
    timed geometry python -u devtools/geometry_eval.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR" --tasks geometry --limit "$MILESTONE_LIMIT"
    timed centroid python -u devtools/geometry_eval.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR" --tasks centroid "${LIMIT_ARGS[@]}"
    ;;
  centroid)
    if [[ -n "$TWO_PASS" ]]; then
      echo "the centroid probe has no two-pass path" >&2
      exit 2
    fi
    timed centroid python -u devtools/geometry_eval.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR" --tasks centroid --save-features "${LIMIT_ARGS[@]}"
    ;;
  *)
    echo "unknown part $PART: scores, captions, milestone or centroid" >&2
    exit 2
    ;;
esac
echo "[tier-a] $PART finished $(date --iso-8601=seconds)"
