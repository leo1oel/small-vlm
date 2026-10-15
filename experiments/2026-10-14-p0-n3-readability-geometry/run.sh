#!/usr/bin/env bash
# Launch N3 from a checkout at the approved commit (docs/running-experiments.md):
#   experiments/2026-10-14-p0-n3-readability-geometry/run.sh measure   # 14 MIG jobs
#   experiments/2026-10-14-p0-n3-readability-geometry/run.sh stats     # 1 CPU job, after them
set -euo pipefail
ID=2026-10-14-p0-n3-readability-geometry
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/$ID
export VLM_LOG_DIR=$ROOT/logs
ARMS=(control conditional direct-ce direct-distill external-arm-e external-siglip2)
declare -A CKPT=(
  [control]=precision-controls-20261006/control/fp32/full
  [conditional]=precision-controls-20261006/conditional/fp32/full
  [direct-ce]=caption-direct-matched-fp32-20261007/ce/full
  [direct-distill]=caption-direct-matched-fp32-20261007/distill/full
  [external-arm-e]=caption-external-arm-e-encoder-20260830/trainable-full
  [external-siglip2]=caption-qwen3-0.6b-siglip2-so400m-naflex-1m
)
submit() { "$REPO/devtools/submit.sh" "$@"; }
case "${1:?measure or stats}" in
  measure)
    for arm in "${ARMS[@]}"; do
      checkpoint=$VLM_CHECKPOINTS/${CKPT[$arm]}/checkpoint-22667
      submit eval --parsable --time=01:00:00 --job-name="n3-geometry-$arm" \
        "$REPO/devtools/analysis_job.slurm" "$ROOT/$arm" geometry_eval.py \
        --checkpoint "$checkpoint" --output-dir "$ROOT/$arm" --tasks geometry,centroid --save-features
      submit eval --parsable --time=01:00:00 --job-name="n3-recap-$arm" \
        "$REPO/devtools/analysis_job.slurm" "$ROOT/$arm" read_shock_score.py \
        --checkpoint "$checkpoint" --eval-dir "$VLM_BENCHMARKS/evalset-recap256" \
        --output "$ROOT/$arm/recap256.jsonl" --conditions image,text_only,shuffled
    done
    for feature in mean pooler; do
      submit eval --parsable --time=00:30:00 --job-name="n3-teacher-$feature" \
        "$REPO/devtools/analysis_job.slurm" "$ROOT/teacher-siglip2-$feature" teacher_geometry.py \
        --output-dir "$ROOT/teacher-siglip2-$feature" --feature "$feature"
    done
    ;;
  stats)
    args=()
    for arm in "${ARMS[@]}"; do
      args+=(--arm "$arm=$ROOT/$arm" --recap "$arm=$ROOT/$arm/recap256.jsonl")
    done
    for feature in mean pooler; do args+=(--teacher "siglip2-$feature=$ROOT/teacher-siglip2-$feature"); done
    args+=(--pair external-arm-e:control --pair external-arm-e:conditional --pair external-siglip2:external-arm-e)
    submit api --parsable --time=01:00:00 --cpus-per-task=4 --mem=32G --job-name=n3-stats \
      "$REPO/devtools/analysis_job.slurm" "$ROOT/stats" geometry_stats.py "${args[@]}" \
      --output "$ROOT/stats/n3.json"
    ;;
esac
