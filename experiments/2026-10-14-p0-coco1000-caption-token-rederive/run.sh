#!/usr/bin/env bash
# Launch P0.1 from a checkout at the approved commit (docs/running-experiments.md):
#   experiments/2026-10-14-p0-coco1000-caption-token-rederive/run.sh score    # 10 MIG scoring jobs
#   experiments/2026-10-14-p0-coco1000-caption-token-rederive/run.sh claims   # CPU claim table
# `score` copies the audit's existing per-sample EOS decompositions and scores the
# checkpoints that lack one; `claims` runs after every scoring job completed.
set -euo pipefail
ID=2026-10-14-p0-coco1000-caption-token-rederive
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/$ID
export VLM_LOG_DIR=$ROOT/logs
CKPT=$VLM_CHECKPOINTS
# Per-sample decompositions from svlm-deep-audit-3 (eos_decomp.py, jobs 354010-354049).
AUDIT=$VLM_SCRATCH/svlm-deep-audit-3/audit/eval
declare -A MISSING=(
  [conditional-bf16]=precision-controls-20261006/conditional/bf16_legacy/full
  [external-siglip2]=caption-qwen3-0.6b-siglip2-so400m-naflex-1m
  [t2-native-ffn]=caption-siglip2-naflex-arm-c-1m-continued-distill
  [t2-external-frozen]=caption-entry-2x2/armc-l1-frozen-22667step
  [t2-external-trained]=caption-qwen3-0.6b-arm-c-encoder-1m
  [t3-control]=caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full
  [t3-gains]=caption-native-arm-e-shared-projection-image-reader-20260829/full
  [t3-kv]=caption-native-arm-e-factorized-reader-20260830/independent-kv-shared-o-full
  [t3-o]=caption-native-arm-e-factorized-reader-20260830/shared-kv-independent-o-full
  [t3-conditional]=caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full
)
case "${1:?score or claims}" in
  score)
    mkdir -p "$ROOT/coco1000"
    for name in control-fp32 conditional-fp32 control-bf16 direct-ce direct-distill external gated; do
      cp -n "$AUDIT/eos-$name.json" "$ROOT/coco1000/"
    done
    (cd "$ROOT/coco1000" && sha256sum eos-*.json > audit-decompositions-sha256.txt)
    for name in "${!MISSING[@]}"; do
      CHECKPOINT=$CKPT/${MISSING[$name]}/checkpoint-22667 EVAL_DIR=$VLM_COCO1000 \
        OUTPUT=$ROOT/coco1000/$name.json ALLOW_UNVERIFIED_OVERLAP=1 \
        "$REPO/devtools/submit.sh" eval --parsable --time=00:30:00 --job-name="p01-$name" \
        "$REPO/devtools/paper_heldout_eval.slurm"
    done
    ;;
  claims)
    cd "$REPO"
    OMP_NUM_THREADS=1 PYTHONPATH="$REPO/src:$REPO/devtools" uv run --no-sync python \
      devtools/coco1000_claims.py "experiments/$ID/claims.json" "$ROOT/claims" \
      --scores-dir "$ROOT/coco1000"
    ;;
esac
