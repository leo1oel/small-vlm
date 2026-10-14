#!/usr/bin/env bash
# Launch P0.2 from a checkout at the approved commit (docs/running-experiments.md):
#   experiments/2026-10-14-p0-capeval-rejudge-2048/run.sh regenerate  # tier A of 6 checkpoints at 2048
#   experiments/2026-10-14-p0-capeval-rejudge-2048/run.sh rejudge     # 3 judge passes on 4 existing fp32 sets
#   experiments/2026-10-14-p0-capeval-rejudge-2048/run.sh summary     # CPU: per-arm and paired tables
# `regenerate` runs devtools/eval_tier_a.sh per checkpoint (COCO-1000 and ReCap-256 scores,
# CAPEval captions at 2048 on a MIG slice, three judge passes after the captions, and the
# tier_a.json summary); `rejudge` copies each existing captions file into its own eval dir
# and judges it three times (no GPU). Every job id is printed for the spec's `jobs:`.
set -euo pipefail
ID=2026-10-14-p0-capeval-rejudge-2048
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/$ID
export VLM_LOG_DIR=$ROOT/logs
CKPT=$VLM_CHECKPOINTS
declare -A REGENERATE=(
  [control-fp32]=precision-controls-20261006/control/fp32/full
  [conditional-fp32]=precision-controls-20261006/conditional/fp32/full
  [control-bf16]=precision-controls-20261006/control/bf16_legacy/full
  [conditional-bf16]=precision-controls-20261006/conditional/bf16_legacy/full
  [external-arm-e]=caption-external-arm-e-encoder-20260830/trainable-full
  [external-siglip2]=caption-qwen3-0.6b-siglip2-so400m-naflex-1m
)
# name=<eval dir with the existing captions>:<checkpoint>:<cap the captions were made with>
declare -A EXISTING=(
  [control-fp32-1024]=precision-controls-20261006/control/fp32/eval:precision-controls-20261006/control/fp32/full:1024
  [conditional-fp32-1024]=precision-controls-20261006/conditional/fp32/eval:precision-controls-20261006/conditional/fp32/full:1024
  [direct-ce-2048]=caption-direct-matched-fp32-20261007/ce/eval-2048:caption-direct-matched-fp32-20261007/ce/full:2048
  [direct-distill-2048]=caption-direct-matched-fp32-20261007/distill/eval-2048:caption-direct-matched-fp32-20261007/distill/full:2048
)
stats() { # eval_stats.py from this checkout, single-threaded (login node, seconds)
  (cd "$REPO" && OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
    PYTHONPATH="$REPO/src:$REPO/devtools" uv run --no-sync python devtools/eval_stats.py "$@")
}
case "${1:?regenerate, rejudge or summary}" in
  regenerate)
    for name in "${!REGENERATE[@]}"; do
      echo "# $name-2048"
      "$REPO/devtools/eval_tier_a.sh" "$CKPT/${REGENERATE[$name]}/checkpoint-22667" \
        "$ROOT/$name-2048" --name "$ID-$name-2048" --time=04:00:00
    done
    ;;
  rejudge)
    for name in "${!EXISTING[@]}"; do
      IFS=: read -r eval_dir checkpoint cap <<< "${EXISTING[$name]}"
      mkdir -p "$ROOT/$name"
      cp -n "$CKPT/$eval_dir/capeval-captions.json" "$ROOT/$name/"
      echo "$CKPT/$eval_dir/capeval-captions.json" > "$ROOT/$name/captions-source.txt"
      stats caption-stats "$ROOT/$name/capeval-captions.json" \
        --checkpoint "$CKPT/$checkpoint/checkpoint-22667" --max-new-tokens "$cap" \
        --output "$ROOT/$name/capeval-caption-stats.json"
      echo "# $name"
      CAPTIONS=$ROOT/$name/capeval-captions.json MODEL_NAME=$ID-$name OUTPUT_DIR=$ROOT/$name/judge \
        "$REPO/devtools/submit.sh" api --parsable --time=02:00:00 --job-name="p02-judge-$name" \
        "$REPO/devtools/eval_capeval_judge.slurm"
    done
    ;;
  summary)
    for name in "${!REGENERATE[@]}" "${!EXISTING[@]}"; do
      dir=$ROOT/$name
      [[ -d $dir ]] || dir=$ROOT/$name-2048
      stats summarize "$dir"
    done
    mkdir -p "$ROOT/compare"
    while read -r id a b; do
      stats compare "$ROOT/$a" "$ROOT/$b" --output "$ROOT/compare/$id.json"
    done < <(jq -r '.comparisons[] | "\(.id) \(.a) \(.b)"' "$HERE/comparisons.json")
    (cd "$REPO" && uv run --no-sync python "$HERE/tables.py" "$ROOT" > "$ROOT/summary.md")
    cat "$ROOT/summary.md"
    ;;
esac
