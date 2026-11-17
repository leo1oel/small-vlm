#!/usr/bin/env bash
#SBATCH --job-name=nmg-preflight
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# E1-gen preflight: prove the generation cut on the real checkpoint before the sweep.
#
#   REPO=$PWD OUT=<dir> devtools/submit.sh eval --time=02:00:00 \
#     experiments/2026-11-16-native-mask-generation/preflight.sh <arm>
#
# Runs preflight.py (the generation checks: committed / bites / blind / delayed or
# reading) and one short uncut ReCap-256 run whose rows must equal the committed ones,
# which is the off path of --read-cut on the scoring half.
set -euo pipefail
ARM=${1:?arm: n-dist or p}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}

case "$ARM" in
  n-dist)
    CKPT=/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667
    SHA=c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c; MODE=single ;;
  p)
    CKPT=/gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/ckpt/n-twopass-s42/checkpoint-22667
    SHA=dcf0e890384e4f278dfff72c8e6d288477de4736bc2f7aca49710eb272b9ac76; MODE=two_pass ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
actual=$(sha256sum "$CKPT/model.safetensors" | cut -d' ' -f1)
[[ "$actual" == "$SHA" ]] || { echo "[preflight] sha256 $actual != $SHA" >&2; exit 3; }
OUT=${OUT:?set OUT}/$ARM
mkdir -p "$OUT"
PATH_ARGS=(); [[ "$MODE" == single ]] || PATH_ARGS=(--self-distill-path "$MODE")

echo "[preflight] $ARM generation checks $(date --iso-8601=seconds)"
python -u experiments/2026-11-16-native-mask-generation/preflight.py "$ARM" \
  --checkpoint "$CKPT" \
  --images-dir "$VLM_BENCHMARKS/CAPEval/data/image" \
  --checklist-jsonl "$VLM_BENCHMARKS/CAPEval/data/checklist.jsonl" \
  --output "$OUT/generation.json" --repo "$REPO"

echo "[preflight] $ARM uncut ReCap-256 rows $(date --iso-8601=seconds)"
rm -f "$OUT/recap256-uncut.jsonl"
VLM_DISABLE_CUDNN_SDPA=1 python -u devtools/read_shock_score.py \
  --checkpoint "$CKPT" --eval-dir "$VLM_BENCHMARKS/evalset-recap256" \
  --output "$OUT/recap256-uncut.jsonl" --conditions image,shuffled --workers 1 \
  --limit "${RECAP_LIMIT:-8}" "${PATH_ARGS[@]}" --read-cut none

# The scripts the sweep actually runs, not the library they call. A run was lost to a
# cut that was armed inside the library and disarmed again before the script used it,
# which left the captions uncut while their metadata still recorded the cut. These two
# conditions must therefore DIFFER, through the same entry points launch.sh uses.
echo "[preflight] $ARM script path $(date --iso-8601=seconds)"
for ENTRY in "uncut none" "cut prefix:14"; do
  read -r NAME CUT <<< "$ENTRY"
  rm -rf "$OUT/script-$NAME"
  mkdir -p "$OUT/script-$NAME"
  python -u -c 'import runpy, torch
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    runpy.run_path("devtools/eval_capeval_caption.py", run_name="__main__")' \
    --checkpoint "$CKPT" \
    --images-dir "$VLM_BENCHMARKS/CAPEval/data/image" \
    --checklist-jsonl "$VLM_BENCHMARKS/CAPEval/data/checklist.jsonl" \
    --output "$OUT/script-$NAME/capeval-captions.json" --max-new-tokens 256 \
    --limit 2 --workers 1 "${PATH_ARGS[@]}" --read-cut "$CUT"
done
VLM_DISABLE_CUDNN_SDPA=1 python -u devtools/read_shock_score.py \
  --checkpoint "$CKPT" --eval-dir "$VLM_BENCHMARKS/evalset-recap256" \
  --output "$OUT/recap256-cut.jsonl" --conditions image,shuffled --workers 1 \
  --limit "${RECAP_LIMIT:-8}" "${PATH_ARGS[@]}" --read-cut prefix:14
echo "[preflight] $ARM finished $(date --iso-8601=seconds)"
