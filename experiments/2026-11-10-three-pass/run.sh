#!/usr/bin/env bash
# Three-pass eval of the two-pass path: one MIG slice per call, from a checkout at the
# recorded commit.
#
#   devtools/submit.sh eval --time=... experiments/2026-11-10-three-pass/run.sh <own|s> fit
#   devtools/submit.sh eval --time=... experiments/2026-11-10-three-pass/run.sh <own|s> coco <cond>...
#   devtools/submit.sh eval --time=... experiments/2026-11-10-three-pass/run.sh <own|s> recap <cond>...
#   devtools/submit.sh eval --time=... experiments/2026-11-10-three-pass/run.sh <own|s> cost <cond>...
#
# own is S-own (SMA-59), s is S (SMA-58). A condition is two-pass (the committed path) or an
# --extra-passes value of devtools/extra_passes.py (e, t, e-ridge, t-ridge, ee, ...); -ridge
# reads <OUT>/maps/<schedule>.pt from the fit. LIMIT=N scores only the first N pairs (and
# fits on N images per partition); OUT overrides the output root.
# coco: the committed COCO-1000 scorer (bf16, math SDPA), correct / shuffled / blank.
# recap: the committed ReCap-256 scorer as tier A runs it (fp32), image and shuffled only.
# cost: devtools/inference_cost.py on the first 100 COCO-1000 images, every condition in
# one job so their wall times compare.
set -euo pipefail
cd "$REPO"
source devtools/cluster_env.sh
export PYTHONPATH=$REPO/src:$REPO/devtools
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
RETURNED=/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed
model=$1
case "$model" in
  own)
    CK=$RETURNED/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667
    SHA=b07b2d169638e7ed4c5c2b6d49471c4d9594bdb096dab9bc729a4e7ed687b688
    ;;
  s)
    CK=$RETURNED/2026-10-24-route-selfdistill/n-selfdistill-s42/checkpoint-22667
    SHA=8725ac7878e1ab8d1d64303d9c0ae2469bff0d56c816962e347764d45b25a640
    ;;
  *)
    echo "usage: run.sh <own|s> fit | coco <cond>... | recap <cond>... | cost <cond>..." >&2
    exit 2
    ;;
esac
OUT=${OUT:-/gpfs/scrubbed/jiawei/svlm-three-pass/run}/$model
RECAP256=$VLM_BENCHMARKS/evalset-recap256
got=$(sha256sum "$CK/model.safetensors" | cut -d' ' -f1)
[[ "$got" == "$SHA" ]] || { echo "sha256 mismatch: $got != $SHA" >&2; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L || true
echo "[three-pass] $model host $(hostname -s) job ${SLURM_JOB_ID:-} head $(git rev-parse HEAD) sha256 ok"
LIMIT_ARGS=()
[[ -z "${LIMIT:-}" ]] || LIMIT_ARGS=(--limit "$LIMIT")

condition_args() {
  [[ "$1" == two-pass ]] && return
  printf '%s\n' --extra-passes "$1"
  [[ "$1" != *-ridge ]] || printf '%s\n' --extra-passes-maps "$OUT/maps/${1%-ridge}.pt"
}

task=$2
shift 2
case "$task" in
  fit)
    "$VLM_VENV/bin/python" -u devtools/extra_passes_fit.py "$CK" "$OUT/maps" \
      --schedule e --schedule t --schedule tt "${LIMIT_ARGS[@]}"
    ;;
  coco)
    for cond in "$@"; do
      mapfile -t extra < <(condition_args "$cond")
      start=$SECONDS
      "$VLM_VENV/bin/python" -u devtools/paper_heldout_score.py "$CK" "$VLM_COCO1000" \
        "$OUT/$cond/coco1000.json" --allow-unverified-overlap --self-distill-path two_pass \
        "${LIMIT_ARGS[@]}" "${extra[@]}"
      echo "[three-pass] coco $cond done in $((SECONDS - start)) s"
    done
    ;;
  recap)
    for cond in "$@"; do
      mapfile -t extra < <(condition_args "$cond")
      start=$SECONDS
      VLM_DISABLE_CUDNN_SDPA=1 "$VLM_VENV/bin/python" -u devtools/read_shock_score.py \
        --checkpoint "$CK" --eval-dir "$RECAP256" --output "$OUT/$cond/recap256.jsonl" \
        --conditions image,shuffled --self-distill-path two_pass "${LIMIT_ARGS[@]}" "${extra[@]}"
      echo "[three-pass] recap $cond done in $((SECONDS - start)) s"
    done
    ;;
  cost)
    arms=()
    for cond in "$@"; do
      suffix=""
      [[ "$cond" == two-pass ]] || suffix=+$cond
      arms+=(--arm "$cond=$CK@two_pass$suffix")
    done
    "$VLM_VENV/bin/python" -u devtools/inference_cost.py "${arms[@]}" \
      --output "$OUT/cost/inference-cost.json" --images "${LIMIT:-100}"
    ;;
  *)
    echo "usage: run.sh <own|s> fit | coco <cond>... | recap <cond>... | cost <cond>..." >&2
    exit 2
    ;;
esac
