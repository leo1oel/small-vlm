#!/usr/bin/env bash
# Every paired comparison and interaction of the decision readout, then the readout itself
# (README, Run):
#   experiments/2026-11-07-thesis-controls/compare.sh <eval root> <SMA-65 eval root> <out dir>
# <eval root>/<dir>/ holds a tier-A dir per arm-path evaluated here: the three arms
# (n-twopass-rsep-s42-twopass, n-reader-joint-s42, n-none-twopass-s42-twopass) and the
# comparators rescored here (n-reader-s42, n-none-s42, x-none-s42, each with its committed
# judge/ added). <SMA-65 eval root> holds SMA-65's: n-twopass-s42-twopass,
# n-twopass-sep-s42-twopass and the single-pass comparators it rescored (n-dist-s42,
# x-dist-s42, n-reader-sep-s42), normally $ROOT/eval65, SMA-65's directories copied with
# their ImageNet-100 rows rescored for the period-free field (README, Run). Writes
# <out dir>/<b>-vs-<a>.json (paired B - A),
# <out dir>/interaction-<name>.json ((D - C) - (B - A)), readout.json and readout.md.
set -euo pipefail
E=${1:?eval root}
E65=${2:?SMA-65 eval root}
OUT=${3:?output dir}
REPO=$(git rev-parse --show-toplevel)
mkdir -p "$OUT/dirs"
for d in n-twopass-rsep-s42-twopass n-reader-joint-s42 n-none-twopass-s42-twopass \
         n-reader-s42 n-none-s42 x-none-s42; do
  ln -sfn "$(realpath "$E/$d")" "$OUT/dirs/$d"
done
for d in n-twopass-s42-twopass n-twopass-sep-s42-twopass n-dist-s42 x-dist-s42 n-reader-sep-s42; do
  ln -sfn "$(realpath "$E65/$d")" "$OUT/dirs/$d"
done
D=$OUT/dirs
pair() {
  python -u "$REPO/devtools/eval_stats.py" compare "$D/$1" "$D/$2" --output "$OUT/$2-vs-$1.json"
}
interaction() {
  local name=$1; shift
  python -u "$REPO/devtools/eval_stats.py" interaction "$D/$1" "$D/$2" "$D/$3" "$D/$4" \
    --output "$OUT/interaction-$name.json"
}
PSEP=n-twopass-rsep-s42-twopass RJOINT=n-reader-joint-s42 PNONE=n-none-twopass-s42-twopass
P=n-twopass-s42-twopass PR=n-twopass-sep-s42-twopass
# The factorial {one pass, two passes} x {shared, separate softmax}.
pair "$P" "$PSEP"
pair n-dist-s42 n-reader-sep-s42
pair x-dist-s42 "$PSEP"
pair "$PR" "$PSEP"
pair n-dist-s42 "$P"
pair n-reader-sep-s42 "$PSEP"
# Normalization against the output map.
pair "$RJOINT" n-reader-sep-s42
pair n-dist-s42 "$RJOINT"
pair n-reader-s42 "$RJOINT"
# The visual prior.
pair "$PNONE" "$P"
pair n-none-s42 "$PNONE"
pair x-none-s42 "$PNONE"
pair x-none-s42 x-dist-s42
interaction separate-softmax-x-two-passes n-dist-s42 n-reader-sep-s42 "$P" "$PSEP"
interaction two-passes-x-visual-prior n-none-s42 "$PNONE" n-dist-s42 "$P"
interaction visual-prior-x-native-two-pass-vs-tower x-none-s42 x-dist-s42 "$PNONE" "$P"
python -u "$REPO/experiments/2026-11-07-thesis-controls/readout.py" "$OUT" \
  --output "$OUT/readout.json" | tee "$OUT/readout.md"
