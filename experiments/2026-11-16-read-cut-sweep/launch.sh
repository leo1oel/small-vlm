#!/usr/bin/env bash
# E1: submit the whole sweep, one MIG slice per (arm, cut).
#
#   REPO=$PWD bash experiments/2026-11-16-read-cut-sweep/launch.sh <sweep dir> [log dir]
#
# 3 arms x 16 cuts: the intact and full-cut anchors plus prefix(d) and suffix(d) at
# d = 4, 7, 10, 14, 18, 21, 24. A condition whose coco1000.json.gz is already there is
# skipped, so a rerun fills only what is missing. Prints the job ids for the README.
set -euo pipefail
SWEEP=${1:?usage: launch.sh <sweep dir> [log dir]}
LOGS=${2:-$(dirname "$SWEEP")/logs}
REPO=${REPO:-$PWD}
mkdir -p "$SWEEP" "$LOGS"
BOUNDARIES=(4 7 10 14 18 21 24)
for ARM in n-dist x-dist p; do
  # P runs two passes per forward, so it gets the longer wall clock.
  TIME=02:00:00; [[ "$ARM" != p ]] || TIME=03:00:00
  CONDITIONS=("intact none" "full prefix:28")
  for D in "${BOUNDARIES[@]}"; do
    CONDITIONS+=("$(printf 'p%02d prefix:%d' "$D" "$D")")
    CONDITIONS+=("$(printf 's%02d suffix:%d' "$D" "$D")")
  done
  for ENTRY in "${CONDITIONS[@]}"; do
    read -r LABEL CUT <<< "$ENTRY"
    if [[ -f "$SWEEP/$ARM/$LABEL/coco1000.json.gz" ]]; then
      echo "skip $ARM $LABEL (already scored)"
      continue
    fi
    ID=$(REPO=$REPO OUT=$SWEEP devtools/submit.sh eval --qos=normal --time="$TIME" \
      --job-name="e1-$ARM-$LABEL" --output="$LOGS/%x-%j.out" \
      experiments/2026-11-16-read-cut-sweep/sweep.sh "$ARM" "$LABEL" "$CUT" | awk '{print $NF}')
    echo "  - {id: $ID, arm: $ARM, cut: $CUT, kind: eval}"
  done
done
