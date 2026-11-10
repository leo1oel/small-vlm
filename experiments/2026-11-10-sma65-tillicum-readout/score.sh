#!/usr/bin/env bash
#SBATCH --job-name=sma65-tillicum-score
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# Score one checkpoint with the committed scorers at this commit (README, Run):
#   REPO=<frozen checkout> devtools/submit.sh eval --time=<t> \
#     experiments/2026-11-10-sma65-tillicum-readout/score.sh <arm> <checkpoint> <single|two_pass> <sha256> <parts>
# <parts> is a comma list of
#   coco      COCO-1000 caption-token and content-token NLL (coco1000.json), paper_heldout_score.py
#   recap     ReCap-256 NLL and gaps (recap256.jsonl), read_shock_score.py in fp32
#   pope_sc   POPE and SugarCrepe with and without the closing period (likelihood/)
#   imagenet  ImageNet-100 zero-shot, committed and period-free top-1 (likelihood-imagenet/)
# The checkpoint's model.safetensors must have <sha256>; the job stops before scoring otherwise.
# Outputs go to $OUT_ROOT/<arm>/ (default /gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/eval).
set -euo pipefail
ARM=${1:?arm}
CHECKPOINT=${2:?checkpoint}
MODE=${3:?single or two_pass}
SHA=${4:?model.safetensors sha256}
PARTS=${5:?parts}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
OUT=${OUT_ROOT:-/gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/eval}/$ARM
mkdir -p "$OUT"
actual=$(sha256sum "$CHECKPOINT/model.safetensors" | cut -d' ' -f1)
if [[ "$actual" != "$SHA" ]]; then
  echo "[score] $CHECKPOINT/model.safetensors sha256 $actual, expected $SHA" >&2
  exit 3
fi
echo "$ARM $CHECKPOINT $MODE sha256 $actual commit $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)" > "$OUT/checkpoint-$SLURM_JOB_ID.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$OUT/checkpoint-$SLURM_JOB_ID.txt"
PATH_ARGS=()
[[ "$MODE" == single ]] || PATH_ARGS=(--self-distill-path "$MODE")
timed() {
  local name=$1 start=$SECONDS
  shift
  echo "[score] $ARM $name start $(date --iso-8601=seconds)"
  "$@"
  echo "[score] $ARM $name done in $((SECONDS - start)) s"
  printf '%s\t%s\t%s\n' "$name" "$((SECONDS - start))" "$SLURM_JOB_ID" >> "$OUT/timings.tsv"
}
IFS=, read -ra parts <<< "$PARTS"
for part in "${parts[@]}"; do
  case "$part" in
    coco)
      timed coco1000 python -u devtools/paper_heldout_score.py "$CHECKPOINT" "$VLM_COCO1000" \
        "$OUT/coco1000.json" --allow-unverified-overlap --workers 1 "${PATH_ARGS[@]}" ;;
    recap)
      timed recap256 env VLM_DISABLE_CUDNN_SDPA=1 python -u devtools/read_shock_score.py \
        --checkpoint "$CHECKPOINT" --eval-dir "$VLM_BENCHMARKS/evalset-recap256" \
        --output "$OUT/recap256.jsonl" "${PATH_ARGS[@]}" ;;
    pope_sc)
      timed pope_sugarcrepe python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
        --output-dir "$OUT/likelihood" --tasks pope,sugarcrepe --period-free --workers 1 "${PATH_ARGS[@]}" ;;
    imagenet)
      timed imagenet python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
        --output-dir "$OUT/likelihood-imagenet" --tasks imagenet100_zeroshot --workers 1 "${PATH_ARGS[@]}" ;;
    *) echo "unknown part $part" >&2; exit 2 ;;
  esac
done
echo "[score] $ARM $PARTS finished $(date --iso-8601=seconds)"
