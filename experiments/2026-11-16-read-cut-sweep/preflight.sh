#!/usr/bin/env bash
#SBATCH --job-name=e1-preflight
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# E1 preflight: prove --read-cut is real, lands where it should, and leaves the
# committed path untouched, before the sweep spends anything.
#
#   REPO=$PWD OUT=<dir> devtools/submit.sh eval --qos=debug --time=01:00:00 \
#     experiments/2026-11-16-read-cut-sweep/preflight.sh <arm>
#
# <arm> is n-dist, x-dist or p. Writes $OUT/<arm>/*.json for check.py to assert on.
set -euo pipefail
ARM=${1:?arm: n-dist, x-dist or p}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
OUT=${OUT:?set OUT}/$ARM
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
  echo "[preflight] $CKPT/model.safetensors sha256 $actual, expected $SHA" >&2
  exit 3
fi
echo "$ARM $CKPT $MODE sha256 $actual" > "$OUT/checkpoint.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$OUT/checkpoint.txt"
PATH_ARGS=(); [[ "$MODE" == single ]] || PATH_ARGS=(--self-distill-path "$MODE")

coco() {  # coco <label> [--read-cut ...]
  local label=$1; shift
  echo "[preflight] coco $label"
  python -u devtools/paper_heldout_score.py "$CKPT" "$VLM_COCO1000" "$OUT/coco-$label.json" \
    --allow-unverified-overlap --workers 1 --limit 24 "${PATH_ARGS[@]}" "$@"
}
# The committed invocation, then the armed-but-empty cut, then the two no-cut
# spellings, then the two full-cut spellings. prefix:0 must equal the committed
# run bit for bit even though arming forces the xmodal attention path.
coco committed
coco prefix0 --read-cut prefix:0
coco suffix28 --read-cut suffix:28
coco prefix28 --read-cut prefix:28
coco suffix0 --read-cut suffix:0
coco prefix14 --read-cut prefix:14
coco suffix14 --read-cut suffix:14

sc() {  # sc <label> [--read-cut ...]
  local label=$1; shift
  echo "[preflight] sugarcrepe $label"
  python -u devtools/likelihood_suite.py --checkpoint "$CKPT" --output-dir "$OUT/sc-$label" \
    --tasks sugarcrepe --period-free --workers 1 --limit 64 "${PATH_ARGS[@]}" "$@"
}
sc committed
sc prefix0 --read-cut prefix:0
sc prefix28 --read-cut prefix:28
sc prefix14 --read-cut prefix:14
echo "[preflight] $ARM done $(date --iso-8601=seconds)"
