#!/usr/bin/env bash
# Launch N6's first test from a checkout at the approved commit:
#   experiments/2026-10-14-p0-n6-image-gain-token-analysis/run.sh submit    # 2 CPU jobs, then 24 MIG shards
#   experiments/2026-10-14-p0-n6-image-gain-token-analysis/run.sh summary   # 1 CPU job, after them
# Every job id is printed as "<kind> <name> <id>" for the spec's jobs list.
set -euo pipefail
ID=2026-10-14-p0-n6-image-gain-token-analysis
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/$ID
export VLM_LOG_DIR=$ROOT/logs
TEACHER=$VLM_CHECKPOINTS/caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667
NATIVE=$VLM_CHECKPOINTS/precision-controls-20261006/control/fp32/full/checkpoint-22667
SET=$ROOT/evalset-heldout50k
TEACHER_SHARDS=16 NATIVE_SHARDS=8
analysis() { "$REPO/devtools/submit.sh" "$1" --parsable "${@:2}"; }
case "${1:?submit or summary}" in
  submit)
    seen=$(analysis api --time=01:00:00 --job-name=n6-heldout "$REPO/devtools/analysis_job.slurm" \
      "$ROOT" stream_heldout.py --state "$NATIVE" --state "$TEACHER" \
      --layout 4:0:331450 --layout 4:1:331450 --output "$ROOT/seen.json")
    echo "heldout replay $seen"
    set_job=$(analysis api --dependency="afterok:$seen" --time=04:00:00 --mem=16G \
      --job-name=n6-materialize "$REPO/devtools/analysis_job.slurm" "$ROOT" \
      materialize_caption_eval_set.py --shard-dir "$VLM_DATASETS/encoder-recap-clean-v1/shards" \
      --output-dir "$SET" --num-samples 50000 --seed 20261014 --exclude-manifest "$ROOT/seen.json" \
      --exclude-manifest "$VLM_BENCHMARKS/evalset-recap256/manifest.json")
    echo "heldout materialize $set_job"
    for ((i = 0; i < TEACHER_SHARDS; i++)); do
      id=$(analysis eval --dependency="afterok:$set_job" --time=02:00:00 --job-name="n6-teacher-$i" \
        "$REPO/devtools/analysis_job.slurm" "$ROOT/scores/teacher" token_image_gain.py score \
        --checkpoint "$TEACHER" --eval-dir "$SET" --output "$ROOT/scores/teacher/shard-$i.npz" \
        --shuffled --shard "$i/$TEACHER_SHARDS")
      echo "eval teacher-$i $id"
    done
    for ((i = 0; i < NATIVE_SHARDS; i++)); do
      id=$(analysis eval --dependency="afterok:$set_job" --time=02:00:00 --job-name="n6-native-$i" \
        "$REPO/devtools/analysis_job.slurm" "$ROOT/scores/native" token_image_gain.py score \
        --checkpoint "$NATIVE" --eval-dir "$SET" --output "$ROOT/scores/native/shard-$i.npz" \
        --shard "$i/$NATIVE_SHARDS")
      echo "eval native-$i $id"
    done
    ;;
  summary)
    # summarize.py (this directory) is token_image_gain.py summarize with a loader that reads
    # each shard array once: the approved one pinned a shard's ids per sample (job 365044, OOM).
    # The bootstrap's 10,000 x 50,000 count matrix and its draws take about 8 GB.
    analysis api --time=01:00:00 --mem=24G --job-name=n6-summary "$REPO/devtools/analysis_job.slurm" \
      "$ROOT" "../experiments/$ID/summarize.py" summarize --teacher "$ROOT/scores/teacher/shard-*.npz" \
      --native "$ROOT/scores/native/shard-*.npz" --output "$ROOT/summary.json"
    ;;
esac
