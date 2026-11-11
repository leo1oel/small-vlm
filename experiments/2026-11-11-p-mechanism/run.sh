#!/usr/bin/env bash
# P mechanism (eval only): one MIG slice per call, from a frozen checkout at the recorded commit.
#
#   devtools/submit.sh eval --time=... experiments/2026-11-11-p-mechanism/run.sh fit
#   devtools/submit.sh eval --time=... experiments/2026-11-11-p-mechanism/run.sh coco <cond>...
#   devtools/submit.sh eval --time=... experiments/2026-11-11-p-mechanism/run.sh recap <cond>...
#   devtools/submit.sh eval --time=... experiments/2026-11-11-p-mechanism/run.sh dla <split>...
#   devtools/submit.sh eval --time=... experiments/2026-11-11-p-mechanism/run.sh words <model>...
#
# Every scoring condition is on P (SMA-65's n-twopass, step 22,667) on its two-pass path:
#   full                   the committed path
#   a a-sink-cut b0 b0.5 b1 c cut-all
#                          C1's second-pass splits (devtools/two_pass_split.py); b0.5 and b1
#                          read P's own maps from `fit`
#   d<k>-ridge, d<k>       the second pass reads pass 1's depth-k rows, through the ridge
#                          map into pass 1's final-row space or raw (devtools/extra_passes.py)
# dla scores the image-message DLA (devtools/caption_image_message_dla.py) under a C1 split.
# words collects the word-level rows (devtools/image_word_level.py) of n-dist, p, s-own or
# x-dist, or n-dist-random (N-dist's word targets, its image rows from re-drawn weights,
# seed 0); every checkpoint's sha256 is checked first.
# LIMIT=N scores only the first N pairs (and fits / collects N images per partition); OUT
# overrides the output root.
set -euo pipefail
cd "$REPO"
source devtools/cluster_env.sh
export PYTHONPATH=$REPO/src:$REPO/devtools
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
SEED=/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed
P=/gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/ckpt/n-twopass-s42/checkpoint-22667
P_SHA=dcf0e890384e4f278dfff72c8e6d288477de4736bc2f7aca49710eb272b9ac76
OUT=${OUT:-/gpfs/scrubbed/jiawei/svlm-p-mechanism/run}
C1_MAPS=$OUT/maps/c1/maps.pt
DEPTH_MAPS=$OUT/maps/depth
DEPTHS=(7 14 20 24)
RECAP256=$VLM_BENCHMARKS/evalset-recap256
LIMIT_ARGS=()
[[ -z "${LIMIT:-}" ]] || LIMIT_ARGS=(--limit "$LIMIT")
command -v nvidia-smi >/dev/null && nvidia-smi -L || true
echo "[p-mech] host $(hostname -s) job ${SLURM_JOB_ID:-} head $(git rev-parse HEAD 2>/dev/null || cat COMMIT)"

check() {  # check <checkpoint dir> <sha256>
  local got
  got=$(sha256sum "$1/model.safetensors" | cut -d' ' -f1)
  [[ "$got" == "$2" ]] || { echo "sha256 mismatch for $1: $got != $2" >&2; exit 3; }
  echo "[p-mech] sha256 ok $1"
}

condition_args() {
  case "$1" in
    full) ;;
    d[0-9]*-ridge) printf '%s\n' --extra-passes "$1" --extra-passes-maps "$DEPTH_MAPS/${1%-ridge}.pt" ;;
    d[0-9]*) printf '%s\n' --extra-passes "$1" ;;
    b0.5 | b1) printf '%s\n' --two-pass-split "$1" --two-pass-split-maps "$C1_MAPS" ;;
    *) printf '%s\n' --two-pass-split "$1" ;;
  esac
}

task=$1
shift
case "$task" in
  fit)
    check "$P" "$P_SHA"
    schedules=()
    for d in "${DEPTHS[@]}"; do schedules+=(--schedule "d$d"); done
    start=$SECONDS
    "$VLM_VENV/bin/python" -u devtools/two_pass_split_fit.py "$P" "$OUT/maps/c1" "${LIMIT_ARGS[@]}"
    echo "[p-mech] c1 maps done in $((SECONDS - start)) s"
    start=$SECONDS
    "$VLM_VENV/bin/python" -u devtools/extra_passes_fit.py "$P" "$DEPTH_MAPS" "${schedules[@]}" \
      "${LIMIT_ARGS[@]}"
    echo "[p-mech] depth maps done in $((SECONDS - start)) s"
    ;;
  coco)
    check "$P" "$P_SHA"
    for cond in "$@"; do
      mapfile -t extra < <(condition_args "$cond")
      start=$SECONDS
      "$VLM_VENV/bin/python" -u devtools/paper_heldout_score.py "$P" "$VLM_COCO1000" \
        "$OUT/$cond/coco1000.json" --allow-unverified-overlap --self-distill-path two_pass \
        "${LIMIT_ARGS[@]}" "${extra[@]}"
      echo "[p-mech] coco $cond done in $((SECONDS - start)) s"
    done
    ;;
  recap)
    check "$P" "$P_SHA"
    for cond in "$@"; do
      mapfile -t extra < <(condition_args "$cond")
      start=$SECONDS
      VLM_DISABLE_CUDNN_SDPA=1 "$VLM_VENV/bin/python" -u devtools/read_shock_score.py \
        --checkpoint "$P" --eval-dir "$RECAP256" --output "$OUT/$cond/recap256.jsonl" \
        --conditions image,shuffled --self-distill-path two_pass "${LIMIT_ARGS[@]}" "${extra[@]}"
      echo "[p-mech] recap $cond done in $((SECONDS - start)) s"
    done
    ;;
  dla)
    check "$P" "$P_SHA"
    for split in "$@"; do
      extra=()
      [[ "$split" == full ]] || extra=(--two-pass-split "$split")
      [[ "$split" != b1 ]] || extra+=(--two-pass-split-maps "$C1_MAPS")
      start=$SECONDS
      VLM_DISABLE_CUDNN_SDPA=1 "$VLM_VENV/bin/python" -u devtools/caption_image_message_dla.py \
        score "$P" "$OUT/dla/$split.npz" --self-distill-path two_pass "${LIMIT_ARGS[@]}" \
        "${extra[@]}"
      echo "[p-mech] dla $split done in $((SECONDS - start)) s"
    done
    ;;
  words)
    for model in "$@"; do
      extra=()
      case "$model" in
        n-dist) ck=$SEED/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667
          sha=c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c path=single ;;
        n-dist-random) ck=$SEED/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667
          sha=c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c path=single
          extra=(--random-init 0) ;;
        x-dist) ck=/gpfs/scrubbed/jiawei/svlm-twopass-bench/xdist-tillicum/checkpoint-22667
          sha=bfae4cf9de5574ffa69bdbaaf266e31d7c0fe5e911db009e37cf0318851f3f48 path=single ;;
        s-own) ck=$SEED/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667
          sha=b07b2d169638e7ed4c5c2b6d49471c4d9594bdb096dab9bc729a4e7ed687b688 path=two_pass ;;
        p) ck=$P sha=$P_SHA path=two_pass ;;
        *) echo "unknown model $model" >&2; exit 2 ;;
      esac
      check "$ck" "$sha"
      start=$SECONDS
      "$VLM_VENV/bin/python" -u devtools/image_word_level.py collect "$ck" \
        "$OUT/words/$model.npz" --self-distill-path "$path" "${LIMIT_ARGS[@]}" "${extra[@]}"
      echo "[p-mech] words $model done in $((SECONDS - start)) s"
    done
    ;;
  *)
    echo "usage: run.sh fit | coco <cond>... | recap <cond>... | dla <split>... | words <model>..." >&2
    exit 2
    ;;
esac
