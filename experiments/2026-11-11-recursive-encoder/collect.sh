#!/usr/bin/env bash
# Copy Arm L's scoring outputs into results/<label>/ (README, Expected outputs), gzipping the
# large row files:
#   experiments/2026-11-11-recursive-encoder/collect.sh <eval root> <label>...
# A <label> is a score.sh condition (k1 ... k5, off, tier-a) or cost.sh's `cost`. Mirrors
# experiments/2026-11-10-sma65-tillicum-readout/collect.sh, so the rows sit in the same
# layout and compression as the committed comparator rows (ImageNet-100 moves from
# likelihood-imagenet/ into likelihood/ there too).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=${1:?eval root}
shift
for LABEL in "$@"; do
  SRC=$E/$LABEL
  DEST=$HERE/results/$LABEL
  mkdir -p "$DEST"
  cp "$SRC"/checkpoint-*.txt "$DEST"/
  # word-level.npz (about 1 GB each) stays on scratch; its analyze summary is what is committed.
  for f in timings.tsv recap256.jsonl recap256.header.json inference-cost.json; do
    if [[ -f $SRC/$f ]]; then cp "$SRC/$f" "$DEST/"; fi
  done
  if [[ -f $SRC/coco1000.json ]]; then gzip -n -c "$SRC/coco1000.json" > "$DEST/coco1000.json.gz"; fi
  if [[ -d $SRC/likelihood || -d $SRC/likelihood-imagenet ]]; then mkdir -p "$DEST/likelihood"; fi
  for task in pope sugarcrepe; do
    if [[ -f $SRC/likelihood/$task.json ]]; then
      cp "$SRC/likelihood/$task.json" "$DEST/likelihood/"
      gzip -n -c "$SRC/likelihood/$task.jsonl" > "$DEST/likelihood/$task.jsonl.gz"
    fi
  done
  if [[ -f $SRC/likelihood-imagenet/imagenet100_zeroshot.json ]]; then
    cp "$SRC/likelihood-imagenet/imagenet100_zeroshot.json" "$DEST/likelihood/"
    gzip -n -c "$SRC/likelihood-imagenet/imagenet100_zeroshot.jsonl" \
      > "$DEST/likelihood/imagenet100_zeroshot.jsonl.gz"
  fi
  ls -R "$DEST"
done
