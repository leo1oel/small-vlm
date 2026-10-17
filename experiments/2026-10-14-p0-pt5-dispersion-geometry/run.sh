#!/usr/bin/env bash
# Launch PT5 from a checkout at the approved commit (docs/running-experiments.md):
#   experiments/2026-10-14-p0-pt5-dispersion-geometry/run.sh geometry   # 6 MIG jobs
#   experiments/2026-10-14-p0-pt5-dispersion-geometry/run.sh stats      # 1 CPU job, after them
set -euo pipefail
ID=2026-10-14-p0-pt5-dispersion-geometry
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/$ID
export VLM_LOG_DIR=$ROOT/logs
declare -A CKPT=(
  [control]=precision-controls-20261006/control/fp32/full
  [conditional]=precision-controls-20261006/conditional/fp32/full
  [direct-ce]=caption-direct-matched-fp32-20261007/ce/full
  [direct-distill]=caption-direct-matched-fp32-20261007/distill/full
  [external-arm-e]=caption-external-arm-e-encoder-20260830/trainable-full
  [external-siglip2]=caption-qwen3-0.6b-siglip2-so400m-naflex-1m
)
case "${1:?geometry or stats}" in
  geometry)
    for arm in "${!CKPT[@]}"; do
      "$REPO/devtools/submit.sh" eval --parsable --time=01:00:00 --job-name="pt5-$arm" \
        "$REPO/devtools/analysis_job.slurm" "$ROOT/$arm" geometry_eval.py \
        --checkpoint "$VLM_CHECKPOINTS/${CKPT[$arm]}/checkpoint-22667" \
        --output-dir "$ROOT/$arm" --tasks geometry --save-features
    done
    ;;
  stats)
    args=()
    for arm in control conditional direct-ce direct-distill external-arm-e external-siglip2; do
      args+=(--arm "$arm=$ROOT/$arm")
    done
    for native in control conditional direct-ce direct-distill; do
      for external in external-arm-e external-siglip2; do args+=(--pair "$external:$native"); done
    done
    "$REPO/devtools/submit.sh" api --parsable --time=01:00:00 --cpus-per-task=4 --mem=32G \
      --job-name=pt5-stats "$REPO/devtools/analysis_job.slurm" "$ROOT/stats" geometry_stats.py \
      "${args[@]}" --output "$ROOT/stats/pt5.json"
    ;;
esac
