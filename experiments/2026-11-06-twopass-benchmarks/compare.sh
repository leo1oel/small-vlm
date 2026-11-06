#!/usr/bin/env bash
# Every paired comparison of the decision readout, the reproduction anchor against the
# committed records, then the readout itself (README, Run):
#   experiments/2026-11-06-twopass-benchmarks/compare.sh <eval root> <committed dir> <out dir>
# <eval root>/<arm>/ holds this experiment's tier-A dirs: the four single-path comparators
# (n-dist-s42, x-dist-s42, n-selfdistill-s42, n-selfdistill-own-s42) and the two two-pass
# arms (<arm>-twopass); <committed dir> comes from assemble_comparators.sh.
# Writes <out dir>/<b>-vs-<a>.json (paired B - A), readout.json and readout.md.
set -euo pipefail
E=${1:?eval root}
COMMITTED=${2:?committed dir}
OUT=${3:?output dir}
REPO=$(git rev-parse --show-toplevel)
mkdir -p "$OUT"
pair() {
  python -u "$REPO/devtools/eval_stats.py" compare "$1" "$2" \
    --output "$OUT/$(basename "$2")-vs-$(basename "$1").json"
}
pair "$E/n-dist-s42" "$E/x-dist-s42"
for arm in n-selfdistill-s42 n-selfdistill-own-s42; do
  for comparator in x-dist-s42 "$arm" n-dist-s42; do
    pair "$E/$comparator" "$E/$arm-twopass"
  done
done
# The own teacher's two-pass path against the shared-weight one.
pair "$E/n-selfdistill-s42-twopass" "$E/n-selfdistill-own-s42-twopass"
python -u "$REPO/experiments/2026-11-06-twopass-benchmarks/readout.py" "$OUT" \
  --eval-root "$E" --committed "$COMMITTED" --output "$OUT/readout.json" | tee "$OUT/readout.md"
