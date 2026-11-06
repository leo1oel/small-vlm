#!/usr/bin/env bash
# The committed merlin records of the four comparators, for the reproduction anchor
# (README, Fairness and anchors):
#   experiments/2026-11-06-twopass-benchmarks/assemble_comparators.sh <committed dir>
# <committed dir>/<arm>/ gets each arm's committed tier_a.json, coco1000.json.gz,
# recap256.jsonl and judge/ for n-dist-s42, x-dist-s42, n-selfdistill-s42 (SMA-58, on
# main) and n-selfdistill-own-s42 (SMA-59, read from origin/exp/sma-59-... until it merges).
set -euo pipefail
OUT=${1:?committed dir}
REPO=$(git rev-parse --show-toplevel)
SMA58=experiments/2026-10-24-route-selfdistill/results
SMA59=experiments/2026-10-31-selfdistill-own-teacher/results
SMA59_REF=${SMA59_REF:-origin/exp/sma-59-2026-10-31-selfdistill-own-teacher}
mkdir -p "$OUT"
for arm in n-dist-s42 x-dist-s42 n-selfdistill-s42; do
  mkdir -p "$OUT/$arm"
  cp -r "$REPO/$SMA58/$arm"/{tier_a.json,coco1000.json.gz,recap256.jsonl,judge} "$OUT/$arm/"
done
arm=n-selfdistill-own-s42
if [[ -d "$REPO/$SMA59/$arm" ]]; then
  cp -r "$REPO/$SMA59/$arm" "$OUT/"
else
  git -C "$REPO" archive "$SMA59_REF" "$SMA59/$arm" | tar -x -C "$OUT" --strip-components=3
fi
for arm in n-dist-s42 x-dist-s42 n-selfdistill-s42 n-selfdistill-own-s42; do
  echo "$OUT/$arm: $(cd "$OUT/$arm" && ls | tr '\n' ' ')"
done
