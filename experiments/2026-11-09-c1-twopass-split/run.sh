#!/usr/bin/env bash
# C1 on S-own's two-pass path: one MIG slice per call, from a checkout at the recorded commit.
#
#   devtools/submit.sh eval --time=... experiments/2026-11-09-c1-twopass-split/run.sh fit
#   devtools/submit.sh eval --time=... experiments/2026-11-09-c1-twopass-split/run.sh coco <split>...
#   devtools/submit.sh eval --time=... experiments/2026-11-09-c1-twopass-split/run.sh recap <split>...
#
# LIMIT=N scores only the first N pairs (smoke); OUT overrides the output root.
# coco: the committed COCO-1000 scorer (bf16, math SDPA), correct / shuffled / blank.
# recap: the committed ReCap-256 scorer as tier A runs it (fp32), image and shuffled only;
# text_only is the second pass alone, which no split changes.
set -euo pipefail
cd "$REPO"
source devtools/cluster_env.sh
export PYTHONPATH=$REPO/src:$REPO/devtools
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
CK=/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667
SHA=b07b2d169638e7ed4c5c2b6d49471c4d9594bdb096dab9bc729a4e7ed687b688
OUT=${OUT:-/gpfs/scrubbed/jiawei/svlm-c1-twopass-split/run}
MAPS=$OUT/maps/maps.pt
RECAP256=$VLM_BENCHMARKS/evalset-recap256
got=$(sha256sum "$CK/model.safetensors" | cut -d' ' -f1)
[[ "$got" == "$SHA" ]] || { echo "sha256 mismatch: $got != $SHA" >&2; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L || true
echo "[c1] host $(hostname -s) job ${SLURM_JOB_ID:-} head $(git rev-parse HEAD) sha256 ok"
LIMIT_ARGS=()
[[ -z "${LIMIT:-}" ]] || LIMIT_ARGS=(--limit "$LIMIT")

split_args() {
  [[ "$1" == full ]] || printf '%s\n' --two-pass-split "$1"
  [[ "$1" != b0.5 && "$1" != b1 ]] || printf '%s\n' --two-pass-split-maps "$MAPS"
}

task=$1
shift
case "$task" in
  fit)
    "$VLM_VENV/bin/python" -u devtools/two_pass_split_fit.py "$CK" "$OUT/maps" "${LIMIT_ARGS[@]}"
    ;;
  coco)
    for split in "$@"; do
      mapfile -t extra < <(split_args "$split")
      start=$SECONDS
      "$VLM_VENV/bin/python" -u devtools/paper_heldout_score.py "$CK" "$VLM_COCO1000" \
        "$OUT/$split/coco1000.json" --allow-unverified-overlap --self-distill-path two_pass \
        "${LIMIT_ARGS[@]}" "${extra[@]}"
      echo "[c1] coco $split done in $((SECONDS - start)) s"
    done
    ;;
  recap)
    for split in "$@"; do
      mapfile -t extra < <(split_args "$split")
      start=$SECONDS
      VLM_DISABLE_CUDNN_SDPA=1 "$VLM_VENV/bin/python" -u devtools/read_shock_score.py \
        --checkpoint "$CK" --eval-dir "$RECAP256" --output "$OUT/$split/recap256.jsonl" \
        --conditions image,shuffled --self-distill-path two_pass "${LIMIT_ARGS[@]}" "${extra[@]}"
      echo "[c1] recap $split done in $((SECONDS - start)) s"
    done
    ;;
  *)
    echo "usage: run.sh fit | coco <split>... | recap <split>..." >&2
    exit 2
    ;;
esac
