#!/usr/bin/env bash
#SBATCH --job-name=nmg
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# E1-gen: one arm at one read cut, on what the cut does to GENERATION.
#
#   REPO=$PWD OUT=<dir> devtools/submit.sh eval --time=10:00:00 \
#     experiments/2026-11-16-native-mask-generation/run.sh <arm> <label> <cut> <task>...
#
# <arm>   n-dist (native single pass) or p (two-pass, captioned and scored on its
#         two-pass path, so the cut lands in its reading pass)
# <label> output directory name (intact, p14)
# <cut>   none or prefix:<d>; `none` is the committed path bit for bit
# <task>  captions  CAPEval captions at 2048 tokens (MATH SDPA, greedy) and their cap
#                   and looping counts, the same protocol as tier A's `captions` part
#         recap     ReCap-256 caption NLL with the real and a shuffled image, fp32,
#                   the same protocol as tier A's `scores` part
#
# The cut rides devtools/read_cut.py's ReadCut.model_forward, which arms E1's edge set on
# the model's own forward and on generate, so a generated caption is cut on its prefill
# and on every cached decode step. Its sink handling is E1's: no image key is exempt.
set -euo pipefail
ARM=${1:?arm: n-dist or p}
LABEL=${2:?label}
CUT=${3:?cut: none or prefix:<d>}
shift 3
[[ $# -gt 0 ]] || { echo "give at least one task: captions, recap" >&2; exit 2; }
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-2048}
LIMIT_ARGS=()
[[ -z "${LIMIT:-}" ]] || LIMIT_ARGS=(--limit "$LIMIT")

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
if [[ "$actual" != "$SHA" ]]; then
  echo "[nmg] $CKPT/model.safetensors sha256 $actual, expected $SHA" >&2
  exit 3
fi
OUT=${OUT:?set OUT}/$ARM/$LABEL
mkdir -p "$OUT"
{
  echo "$ARM $LABEL cut=$CUT $CKPT $MODE sha256 $actual job ${SLURM_JOB_ID:-local}"
  echo "commit $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "max_new_tokens $MAX_NEW_TOKENS limit ${LIMIT:-none}"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
} > "$OUT/provenance.txt"

PATH_ARGS=(); [[ "$MODE" == single ]] || PATH_ARGS=(--self-distill-path "$MODE")
timed() {
  local name=$1 start=$SECONDS
  shift
  echo "[nmg] $ARM $LABEL $name start $(date --iso-8601=seconds)"
  "$@"
  printf '%s\t%s\t%s\n' "$name" "$((SECONDS - start))" "${SLURM_JOB_ID:-local}" >> "$OUT/timings.tsv"
}

for TASK in "$@"; do
  case "$TASK" in
    captions)
      # The MATH backend and the full-caption protocol, as tier A's captions part runs it.
      timed capeval-captions python -u -c 'import runpy, torch
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    runpy.run_path("devtools/eval_capeval_caption.py", run_name="__main__")' \
        --checkpoint "$CKPT" \
        --images-dir "$VLM_BENCHMARKS/CAPEval/data/image" \
        --checklist-jsonl "$VLM_BENCHMARKS/CAPEval/data/checklist.jsonl" \
        --output "$OUT/capeval-captions.json" --max-new-tokens "$MAX_NEW_TOKENS" \
        --workers 1 "${LIMIT_ARGS[@]}" "${PATH_ARGS[@]}" --read-cut "$CUT"
      timed caption-stats python -u devtools/eval_stats.py caption-stats \
        "$OUT/capeval-captions.json" --checkpoint "$CKPT" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output "$OUT/capeval-caption-stats.json"
      ;;
    recap)
      # fp32, as the read-shock scout measured image use. Only the image and shuffled
      # conditions: text_blocked is the gate, which acts on the cut's own edges, and the
      # two-pass path drops it anyway.
      timed recap256 env VLM_DISABLE_CUDNN_SDPA=1 python -u devtools/read_shock_score.py \
        --checkpoint "$CKPT" --eval-dir "$VLM_BENCHMARKS/evalset-recap256" \
        --output "$OUT/recap256.jsonl" --conditions image,shuffled --workers 1 \
        "${LIMIT_ARGS[@]}" "${PATH_ARGS[@]}" --read-cut "$CUT"
      ;;
    *) echo "unknown task $TASK" >&2; exit 2 ;;
  esac
done
echo "[nmg] $ARM $LABEL finished $(date --iso-8601=seconds)"
