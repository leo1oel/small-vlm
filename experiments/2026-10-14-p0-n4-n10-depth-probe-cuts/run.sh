#!/usr/bin/env bash
# Launch N4/N10 from a checkout at the approved commit (docs/running-experiments.md):
#   experiments/2026-10-14-p0-n4-n10-depth-probe-cuts/run.sh measure   # 15 MIG jobs
#   experiments/2026-10-14-p0-n4-n10-depth-probe-cuts/run.sh stats     # login node, after them
set -euo pipefail
ID=2026-10-14-p0-n4-n10-depth-probe-cuts
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/$ID
export VLM_LOG_DIR=$ROOT/logs
ARMS=(control conditional direct-ce external-arm-e external-siglip2)
declare -A CKPT=(
  [control]=precision-controls-20261006/control/fp32/full
  [conditional]=precision-controls-20261006/conditional/fp32/full
  [direct-ce]=caption-direct-matched-fp32-20261007/ce/full
  [external-arm-e]=caption-external-arm-e-encoder-20260830/trainable-full
  [external-siglip2]=caption-qwen3-0.6b-siglip2-so400m-naflex-1m
)
declare -A SETS=([coco1000]=$VLM_COCO1000 [recap256]=$VLM_BENCHMARKS/evalset-recap256)
case "${1:?measure or stats}" in
  measure)
    for arm in "${ARMS[@]}"; do
      checkpoint=$VLM_CHECKPOINTS/${CKPT[$arm]}/checkpoint-22667
      "$REPO/devtools/submit.sh" eval --parsable --time=00:45:00 --job-name="n4-probe-$arm" \
        "$REPO/devtools/analysis_job.slurm" "$ROOT/$arm" geometry_eval.py \
        --checkpoint "$checkpoint" --output-dir "$ROOT/$arm" --tasks centroid --save-features
      for set in coco1000 recap256; do
        # A rerun resumes after the rows already written.
        "$REPO/devtools/submit.sh" eval --parsable --time=04:00:00 --job-name="n4-cuts-$arm-$set" \
          "$REPO/devtools/analysis_job.slurm" "$ROOT/$arm" caption_attention_cuts.py \
          --checkpoint "$checkpoint" --eval-set-dir "${SETS[$set]}" \
          --output "$ROOT/$arm/cuts-$set.jsonl" --cuts window:4
      done
    done
    ;;
  stats)
    cd "$REPO"
    for set in coco1000 recap256; do
      args=()
      for arm in "${ARMS[@]}"; do
        args+=(--arm "$arm=$ROOT/$arm/cuts-$set.jsonl:$ROOT/$arm/centroid_correct.json")
      done
      for native in control conditional direct-ce; do
        for external in external-arm-e external-siglip2; do args+=(--pair "$external:$native"); done
      done
      OMP_NUM_THREADS=1 PYTHONPATH="$REPO/src:$REPO/devtools" uv run --no-sync python \
        devtools/cuts_stats.py depth "${args[@]}" --output "$ROOT/stats/depth-$set.json"
    done
    ;;
esac
