#!/usr/bin/env bash
# score.sh <arm>  (run from the frozen checkout, through experiments/2026-11-09-image-message-dla/job.sh)
#
# arm: n-dist (single pass, the reference) or one of C1's second-pass conditions of S-own's
# two-pass path: full, a, b1, b0 (devtools/two_pass_split.py; b1 reads C1's fitted maps).
# LIMIT=N scores only the first N images (smoke); OUT overrides the output directory.
set -euo pipefail
ARM=$1
OUT=${OUT:-/gpfs/scrubbed/jiawei/svlm-dla-under-split/out}
SEED=/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed
MAPS=/gpfs/scrubbed/jiawei/svlm-c1-twopass-split/run/maps/maps.pt
MAPS_SHA=128d7c043854831de0b5db0d48c474862da8a27926b34900d4152a5bbb450a79
case "$ARM" in
  n-dist)
    CK=$SEED/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667
    SHA=c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c
    EXTRA=(--self-distill-path single)
    ;;
  full | a | b0 | b1)
    CK=$SEED/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667
    SHA=b07b2d169638e7ed4c5c2b6d49471c4d9594bdb096dab9bc729a4e7ed687b688
    EXTRA=(--self-distill-path two_pass --two-pass-split "$ARM")
    if [[ "$ARM" == b1 ]]; then
      got=$(sha256sum "$MAPS" | cut -d' ' -f1)
      [[ "$got" == "$MAPS_SHA" ]] || { echo "maps sha256 mismatch: $got != $MAPS_SHA" >&2; exit 3; }
      EXTRA+=(--two-pass-split-maps "$MAPS")
    fi
    ;;
  *)
    echo "usage: score.sh n-dist|full|a|b0|b1" >&2
    exit 2
    ;;
esac
got=$(sha256sum "$CK/model.safetensors" | cut -d' ' -f1)
[[ "$got" == "$SHA" ]] || { echo "sha256 mismatch for $ARM: $got != $SHA" >&2; exit 3; }
echo "[dla-split] $ARM sha256 ok $got"
mkdir -p "$OUT"
uv run --no-sync python -u devtools/caption_image_message_dla.py score "$CK" "$OUT/$ARM.npz" \
  ${LIMIT:+--limit "$LIMIT"} "${EXTRA[@]}"
