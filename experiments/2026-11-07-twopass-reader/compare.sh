#!/usr/bin/env bash
# Every paired comparison of the decision readout, then the readout itself (README, Run):
#   experiments/2026-11-07-twopass-reader/compare.sh <eval root> <out dir>
# <eval root>/<arm>/ holds a tier-A dir per arm: the two arms' two-pass paths
# (n-twopass-s42-twopass, n-twopass-sep-s42-twopass), S-own's two-pass path rerun here
# (n-selfdistill-own-s42-twopass), and the single-pass comparators rescored here
# (n-dist-s42, x-dist-s42, n-reader-sep-s42, each with its committed judge/ added).
# Writes <out dir>/<b>-vs-<a>.json (paired B - A), readout.json and readout.md.
set -euo pipefail
E=${1:?eval root}
OUT=${2:?output dir}
REPO=$(git rev-parse --show-toplevel)
mkdir -p "$OUT"
pair() {
  python -u "$REPO/devtools/eval_stats.py" compare "$E/$1" "$E/$2" --output "$OUT/$2-vs-$1.json"
}
P=n-twopass-s42-twopass
PR=n-twopass-sep-s42-twopass
pair "$P" "$PR"
pair x-dist-s42 "$PR"
pair x-dist-s42 "$P"
pair n-selfdistill-own-s42-twopass "$P"
pair n-reader-sep-s42 "$PR"
pair n-dist-s42 "$P"
pair n-dist-s42 x-dist-s42
python -u "$REPO/experiments/2026-11-07-twopass-reader/readout.py" "$OUT" \
  --output "$OUT/readout.json" | tee "$OUT/readout.md"
