#!/usr/bin/env bash
# score.sh <arm> <checkpoint dir> <single|two_pass> <expected model.safetensors sha256>  (run from the frozen checkout)
set -euo pipefail
ARM=$1 CK=$2 SDP=$3 SHA=$4
got=$(sha256sum "$CK/model.safetensors" | cut -d' ' -f1)
[[ "$got" == "$SHA" ]] || { echo "sha256 mismatch for $ARM: $got != $SHA" >&2; exit 3; }
echo "[dla] $ARM sha256 ok $got"
uv run --no-sync python -u devtools/caption_image_message_dla.py score "$CK" \
  /gpfs/scrubbed/jiawei/svlm-image-message-dla/out/$ARM.npz --self-distill-path "$SDP"
