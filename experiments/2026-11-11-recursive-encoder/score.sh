#!/usr/bin/env bash
#SBATCH --job-name=arm-l-score
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# Score one checkpoint of Arm L with the committed scorers, at one encoding depth:
#   REPO=<frozen checkout> devtools/submit.sh eval --time=<t> \
#     experiments/2026-11-11-recursive-encoder/score.sh <label> <checkpoint> <sha256> <parts> [K]
# <parts> is a comma list of
#   coco      COCO-1000 caption-token and content-token NLL (coco1000.json), paper_heldout_score.py
#   recap     ReCap-256 NLL and gaps (recap256.jsonl), read_shock_score.py in fp32
#   pope_sc   POPE and SugarCrepe with and without the closing period (likelihood/)
#   imagenet  ImageNet-100 zero-shot, committed and period-free top-1 (likelihood-imagenet/)
#   word      per-layer word-level top-1 of the image rows (image_word_level.py collect)
# [K] is the encoding depth: the depth curve's K = 1..5 through --recursive-iterations, 0
# or absent keeps the checkpoint's trained depth, and `off` scores a loop-less VIEW of the
# same weights (symlinks beside a config.json with model.recursive_encode false), which is
# the anchor K = 1 must match image by image. Only coco, recap and word take a depth; the
# likelihood suite has no depth flag and always runs the trained one.
# Everything else matches the sibling arms' scorer
# (experiments/2026-11-10-sma65-tillicum-readout/score.sh), so the rows this writes are
# directly comparable with the committed P, S-own, N-dist and X-dist rows.
# The checkpoint's model.safetensors must have <sha256>; the job stops before scoring otherwise.
# Outputs go to $OUT_ROOT/<label>/ (default /gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l/eval).
set -euo pipefail
LABEL=${1:?label, e.g. n-loop-s42-k3}
CHECKPOINT=${2:?checkpoint}
SHA=${3:?model.safetensors sha256}
PARTS=${4:?parts}
DEPTH=${5:-0}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
OUT=${OUT_ROOT:-/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l/eval}/$LABEL
mkdir -p "$OUT"
actual=$(sha256sum "$CHECKPOINT/model.safetensors" | cut -d' ' -f1)
if [[ "$actual" != "$SHA" ]]; then
  echo "[score] $CHECKPOINT/model.safetensors sha256 $actual, expected $SHA" >&2
  exit 3
fi
case "$DEPTH" in
  off | 0) ;;
  *[!0-9]*)
    echo "[score] depth must be a non-negative integer or off, got $DEPTH" >&2
    exit 2
    ;;
esac
# The loop reads through the two-pass path, exactly as P does.
DEPTH_ARGS=()
if [[ "$DEPTH" == off ]]; then
  # The anchor's loop-less view: the same tensors, a config.json without the loop. The
  # loop's own keys then load as unexpected and nothing of it is built, so this is P's
  # structure on Arm L's weights -- what K = 1 claims to be.
  VIEW=$OUT/no-loop-checkpoint
  rm -rf "$VIEW"
  mkdir -p "$VIEW"
  for file in "$CHECKPOINT"/*; do
    [[ "$(basename "$file")" == config.json ]] || ln -s "$file" "$VIEW/"
  done
  python -u - "$CHECKPOINT/config.json" "$VIEW/config.json" <<'PY'
import json, sys
config = json.load(open(sys.argv[1]))
if not config.get("recursive_encode"):
    raise SystemExit(f"{sys.argv[1]} is not a looped-encoder checkpoint")
config["recursive_encode"] = False
json.dump(config, open(sys.argv[2], "w"), indent=2)
PY
  CHECKPOINT=$VIEW
elif [[ "$DEPTH" -gt 0 ]]; then
  DEPTH_ARGS=(--recursive-iterations "$DEPTH")
fi
{
  echo "$LABEL $CHECKPOINT depth=$DEPTH sha256 $actual commit $(git -C "$REPO" rev-parse HEAD)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} > "$OUT/checkpoint-$SLURM_JOB_ID.txt"
timed() {
  local name=$1 start=$SECONDS
  shift
  echo "[score] $LABEL $name start $(date --iso-8601=seconds)"
  "$@"
  echo "[score] $LABEL $name done in $((SECONDS - start)) s"
  printf '%s\t%s\t%s\n' "$name" "$((SECONDS - start))" "$SLURM_JOB_ID" >> "$OUT/timings.tsv"
}
IFS=, read -ra parts <<< "$PARTS"
for part in "${parts[@]}"; do
  case "$part" in
    coco)
      timed coco1000 python -u devtools/paper_heldout_score.py "$CHECKPOINT" "$VLM_COCO1000" \
        "$OUT/coco1000.json" --allow-unverified-overlap --workers 1 \
        --self-distill-path two_pass "${DEPTH_ARGS[@]}" ;;
    recap)
      timed recap256 env VLM_DISABLE_CUDNN_SDPA=1 python -u devtools/read_shock_score.py \
        --checkpoint "$CHECKPOINT" --eval-dir "$VLM_BENCHMARKS/evalset-recap256" \
        --output "$OUT/recap256.jsonl" --self-distill-path two_pass "${DEPTH_ARGS[@]}" ;;
    pope_sc)
      [[ ${#DEPTH_ARGS[@]} -eq 0 ]] || { echo "[score] pope_sc takes no depth" >&2; exit 2; }
      timed pope_sugarcrepe python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
        --output-dir "$OUT/likelihood" --tasks pope,sugarcrepe --period-free --workers 1 \
        --self-distill-path two_pass ;;
    imagenet)
      [[ ${#DEPTH_ARGS[@]} -eq 0 ]] || { echo "[score] imagenet takes no depth" >&2; exit 2; }
      timed imagenet python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
        --output-dir "$OUT/likelihood-imagenet" --tasks imagenet100_zeroshot --workers 1 \
        --self-distill-path two_pass ;;
    word)
      # The encoding quality of the rows the reading pass reads, per layer, on the same
      # class-held-out ridge map and shuffled-name tables as the committed streams.
      timed word_level python -u devtools/image_word_level.py collect "$CHECKPOINT" \
        "$OUT/word-level.npz" --self-distill-path two_pass "${DEPTH_ARGS[@]}" ;;
    *) echo "unknown part $part" >&2; exit 2 ;;
  esac
done
echo "[score] $LABEL $PARTS finished $(date --iso-8601=seconds)"
