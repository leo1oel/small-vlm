#!/usr/bin/env bash
# Copy one arm's scoring outputs into results/<arm>/ (README, Run), gzipping the large row files:
#   experiments/2026-11-10-sma65-tillicum-readout/collect.sh <eval root> <arm>
set -euo pipefail
E=${1:?eval root}
ARM=${2:?arm}
SRC=$E/$ARM
DEST=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/results/$ARM
mkdir -p "$DEST"
cp "$SRC"/checkpoint-*.txt "$SRC"/timings.tsv "$DEST"/
if [[ -f $SRC/coco1000.json ]]; then gzip -n -c "$SRC/coco1000.json" > "$DEST/coco1000.json.gz"; fi
for f in recap256.jsonl recap256.header.json; do
  if [[ -f $SRC/$f ]]; then cp "$SRC/$f" "$DEST/"; fi
done
if [[ -d $SRC/likelihood || -d $SRC/likelihood-imagenet ]]; then mkdir -p "$DEST/likelihood"; fi
for task in pope sugarcrepe; do
  if [[ -f $SRC/likelihood/$task.json ]]; then
    cp "$SRC/likelihood/$task.json" "$DEST/likelihood/"
    gzip -n -c "$SRC/likelihood/$task.jsonl" > "$DEST/likelihood/$task.jsonl.gz"
  fi
done
if [[ -f $SRC/likelihood-imagenet/imagenet100_zeroshot.json ]]; then
  cp "$SRC/likelihood-imagenet/imagenet100_zeroshot.json" "$DEST/likelihood/"
  gzip -n -c "$SRC/likelihood-imagenet/imagenet100_zeroshot.jsonl" > "$DEST/likelihood/imagenet100_zeroshot.jsonl.gz"
fi
ls -R "$DEST"
