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
    "$OUTPUT_DIR/coco1000.json" --allow-unverified-overlap "${LIMIT_ARGS[@]}"
}

recap256() {
  # fp32 scoring, as the read-shock scout measured image use; resumes after the rows
  # already in the file.
  timed recap256 env VLM_DISABLE_CUDNN_SDPA=1 python -u devtools/read_shock_score.py \
    --checkpoint "$CHECKPOINT" --eval-dir "$RECAP256" --output "$OUTPUT_DIR/recap256.jsonl" \
    "${LIMIT_ARGS[@]}"
}

case "$PART" in
  scores)
    coco1000
    recap256
    timed likelihood python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR/likelihood" "${LIMIT_ARGS[@]}"
    timed geometry python -u devtools/geometry_eval.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR" --tasks geometry,centroid "${LIMIT_ARGS[@]}"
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
      "${LIMIT_ARGS[@]}"
    timed caption-stats python -u devtools/eval_stats.py caption-stats \
      "$OUTPUT_DIR/capeval-captions.json" --checkpoint "$CHECKPOINT" \
      --max-new-tokens "$MAX_NEW_TOKENS" --output "$OUTPUT_DIR/capeval-caption-stats.json"
    ;;
  milestone)
    coco1000
    recap256
    MILESTONE_LIMIT=${LIMIT:-256}
    timed geometry python -u devtools/geometry_eval.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR" --tasks geometry --limit "$MILESTONE_LIMIT"
    timed centroid python -u devtools/geometry_eval.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR" --tasks centroid "${LIMIT_ARGS[@]}"
    ;;
  centroid)
    timed centroid python -u devtools/geometry_eval.py --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT_DIR" --tasks centroid --save-features "${LIMIT_ARGS[@]}"
    ;;
  *)
    echo "unknown part $PART: scores, captions, milestone or centroid" >&2
    exit 2
    ;;
esac
echo "[tier-a] $PART finished $(date --iso-8601=seconds)"
