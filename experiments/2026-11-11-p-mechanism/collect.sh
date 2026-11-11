#!/usr/bin/env bash
# Copy the small outputs of run.sh into results/ (login node, no Python):
#   experiments/2026-11-11-p-mechanism/collect.sh [run output root]
# coco1000.json is gzipped; recap256.jsonl and its header, the maps' JSON reports, the
# word-level and DLA summaries are copied as they are. Large files (maps.pt, the
# collected word-level rows, the DLA .npz) stay on scratch.
set -euo pipefail
RUN=${1:-/gpfs/scrubbed/jiawei/svlm-p-mechanism/run}
RESULTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/results
mkdir -p "$RESULTS"
for dir in "$RUN"/*/; do
  cond=$(basename "$dir")
  case "$cond" in maps | words | dla) continue ;; esac
  mkdir -p "$RESULTS/$cond"
  [[ ! -f "$dir/coco1000.json" ]] || gzip -c "$dir/coco1000.json" >"$RESULTS/$cond/coco1000.json.gz"
  for f in recap256.jsonl recap256.header.json; do
    [[ ! -f "$dir/$f" ]] || cp "$dir/$f" "$RESULTS/$cond/$f"
  done
done
[[ ! -f "$RUN/maps/c1/maps.json" ]] || cp "$RUN/maps/c1/maps.json" "$RESULTS/maps-c1.json"
[[ ! -f "$RUN/maps/depth/maps.json" ]] || cp "$RUN/maps/depth/maps.json" "$RESULTS/maps-depth.json"
for sub in words dla; do
  if [[ -d "$RUN/$sub/summary" ]]; then
    mkdir -p "$RESULTS/$sub"
    cp "$RUN/$sub/summary"/*.json "$RUN/$sub/summary"/*.md "$RESULTS/$sub/"
  fi
done
