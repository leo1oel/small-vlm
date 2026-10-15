#!/usr/bin/env bash
# Launch P0.3 from a checkout at the approved commit (docs/running-experiments.md):
#   experiments/2026-10-14-p0-message-norms-layer-cuts-fp32/run.sh measure   # 26 MIG jobs
#   experiments/2026-10-14-p0-message-norms-layer-cuts-fp32/run.sh claims    # login node, after them
#   experiments/2026-10-14-p0-message-norms-layer-cuts-fp32/run.sh recap-cuts ARM...  # resubmit ReCap cuts
# ReCap-256 cuts run with --validate-first 0: the script's repeat check compares two float32
# sums of long captions' token losses at 1e-4 absolute, which their rounding alone exceeds
# (SMA-17's jobs 361963-361975 stopped there while the repeat was exactly equal, diagnostic
# job 362099); the COCO-1000 runs keep every runtime check.
set -euo pipefail
ID=2026-10-14-p0-message-norms-layer-cuts-fp32
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/$ID
export VLM_LOG_DIR=$ROOT/logs
# E5's bf16-era handoff outputs (jobs 324105_[0-2]).
E5=$VLM_RUNS_ROOT/capeval/analysis/reader-handoff-e5-complete-20260923
declare -A CKPT=(
  [control]=precision-controls-20261006/control/fp32/full
  [conditional]=precision-controls-20261006/conditional/fp32/full
  [control-bf16]=precision-controls-20261006/control/bf16_legacy/full
  [direct-ce]=caption-direct-matched-fp32-20261007/ce/full
  [external-arm-e]=caption-external-arm-e-encoder-20260830/trainable-full
  [e5-control]=caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full
)
ARMS=(control conditional control-bf16 direct-ce external-arm-e)
declare -A SETS=([coco1000]=$VLM_COCO1000 [recap256]=$VLM_BENCHMARKS/evalset-recap256)
job() { "$REPO/devtools/submit.sh" eval --parsable "$@"; }
cuts() {
  local arm=$1 set=$2 validate=()
  [[ $set == recap256 ]] && validate=(--validate-first 0)
  # A rerun resumes after the rows already written.
  job --time=02:00:00 --job-name="p03-cuts-$arm-$set" "$REPO/devtools/analysis_job.slurm" \
    "$ROOT/cuts-$set" caption_attention_cuts.py \
    --checkpoint "$VLM_CHECKPOINTS/${CKPT[$arm]}/checkpoint-22667" \
    --eval-set-dir "${SETS[$set]}" --output "$ROOT/cuts-$set/$arm.jsonl" \
    --cuts prefix:7,14,21,28 --cuts suffix:14 "${validate[@]}"
}
case "${1:?measure, recap-cuts or claims}" in
  measure)
    for arm in "${ARMS[@]}" e5-control; do
      checkpoint=$VLM_CHECKPOINTS/${CKPT[$arm]}/checkpoint-22667
      job --time=01:00:00 --job-name="p03-handoff-$arm" "$REPO/devtools/analysis_job.slurm" \
        "$ROOT/handoff/$arm" reader_handoff_audit.py --checkpoint "$checkpoint" \
        --output "$ROOT/handoff/$arm" --capture-layers 1-28 --workers 1
    done
    for arm in "${ARMS[@]}"; do
      checkpoint=$VLM_CHECKPOINTS/${CKPT[$arm]}/checkpoint-22667
      for set in coco1000 recap256; do
        job --time=01:00:00 --job-name="p03-messages-$arm-$set" "$REPO/devtools/analysis_job.slurm" \
          "$ROOT/messages-$set/$arm" geometry_eval.py --checkpoint "$checkpoint" \
          --output-dir "$ROOT/messages-$set/$arm" --coco1000 "${SETS[$set]}" --tasks geometry --save-features
        cuts "$arm" "$set"
      done
    done
    ;;
  recap-cuts)
    shift
    for arm in "$@"; do cuts "$arm" recap256; done
    ;;
  claims)
    cd "$REPO"
    export OMP_NUM_THREADS=1 PYTHONPATH="$REPO/src:$REPO/devtools"
    for set in coco1000 recap256; do
      args=()
      for arm in "${ARMS[@]}"; do args+=(--arm "$arm=$ROOT/cuts-$set/$arm.jsonl"); done
      uv run --no-sync python devtools/cuts_stats.py table "${args[@]}" \
        --pair control:conditional --pair control-bf16:control --pair control:external-arm-e \
        --output "$ROOT/stats/cuts-$set.json"
    done
    uv run --no-sync python "experiments/$ID/claims.py" "$ROOT" "$E5" "$ROOT/claims"
    ;;
esac
