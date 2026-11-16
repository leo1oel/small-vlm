#!/usr/bin/env bash
#SBATCH --job-name=e1-sweep
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# E1: score one arm at one read cut on COCO-1000, POPE and SugarCrepe.
#
#   REPO=$PWD OUT=<dir> devtools/submit.sh eval --time=02:30:00 \
#     experiments/2026-11-16-read-cut-sweep/sweep.sh <arm> <label> <cut>
#
# <arm>   n-dist (native single pass), x-dist (external tower), p (two-pass, scored
#         on its two-pass path, so the cut lands in its reading pass)
# <label> the output directory name (intact, full, p14, s14, ...)
# <cut>   none, prefix:<d> or prefix/suffix:<d>; `none` is the committed path, which
#         makes the intact arm reproduce the committed rows exactly
set -euo pipefail
ARM=${1:?arm: n-dist, x-dist or p}
LABEL=${2:?label}
CUT=${3:?cut: none, prefix:<d> or suffix:<d>}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
OUT=${OUT:?set OUT}/$ARM/$LABEL
mkdir -p "$OUT"

case "$ARM" in
  n-dist)
    CKPT=/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667
    SHA=c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c; MODE=single ;;
  x-dist)
    CKPT=/gpfs/scrubbed/jiawei/svlm-twopass-bench/xdist-tillicum/checkpoint-22667
    SHA=bfae4cf9de5574ffa69bdbaaf266e31d7c0fe5e911db009e37cf0318851f3f48; MODE=single ;;
  p)
    CKPT=/gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/ckpt/n-twopass-s42/checkpoint-22667
    SHA=dcf0e890384e4f278dfff72c8e6d288477de4736bc2f7aca49710eb272b9ac76; MODE=two_pass ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
actual=$(sha256sum "$CKPT/model.safetensors" | cut -d' ' -f1)
if [[ "$actual" != "$SHA" ]]; then
  echo "[sweep] $CKPT/model.safetensors sha256 $actual, expected $SHA" >&2
  exit 3
fi
{
  echo "$ARM $LABEL cut=$CUT $CKPT $MODE sha256 $actual job $SLURM_JOB_ID"
  echo "commit $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} > "$OUT/provenance.txt"

PATH_ARGS=(); [[ "$MODE" == single ]] || PATH_ARGS=(--self-distill-path "$MODE")
timed() {
  local name=$1 start=$SECONDS
  shift
  echo "[sweep] $ARM $LABEL $name start $(date --iso-8601=seconds)"
  "$@"
  printf '%s\t%s\t%s\n' "$name" "$((SECONDS - start))" "$SLURM_JOB_ID" >> "$OUT/timings.tsv"
}
timed coco1000 python -u devtools/paper_heldout_score.py "$CKPT" "$VLM_COCO1000" \
  "$OUT/coco1000.json" --allow-unverified-overlap --workers 1 \
  "${PATH_ARGS[@]}" --read-cut "$CUT"
timed pope_sugarcrepe python -u devtools/likelihood_suite.py --checkpoint "$CKPT" \
  --output-dir "$OUT/likelihood" --tasks pope,sugarcrepe --period-free --workers 1 \
  "${PATH_ARGS[@]}" --read-cut "$CUT"
gzip -f "$OUT/coco1000.json" "$OUT/likelihood/pope.jsonl" "$OUT/likelihood/sugarcrepe.jsonl"
echo "[sweep] $ARM $LABEL finished $(date --iso-8601=seconds)"
