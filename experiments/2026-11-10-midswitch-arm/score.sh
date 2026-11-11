#!/usr/bin/env bash
#SBATCH --job-name=midswitch-score
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# Score one single-pass checkpoint with the committed scorers at this commit (README, Run):
#   REPO=<checkout at commit> devtools/submit.sh eval --time=<t> \
#     experiments/2026-11-10-midswitch-arm/score.sh <arm> <checkpoint> <sha256> <parts>
# <parts> is a comma list of
#   coco      COCO-1000 caption-token and content-token NLL (coco1000.json), paper_heldout_score.py
#   recap     ReCap-256 NLL and gaps (recap256.jsonl), read_shock_score.py in fp32
#   pope_sc   POPE and SugarCrepe with and without the closing period (likelihood/)
#   imagenet  ImageNet-100 zero-shot, committed and period-free top-1 (likelihood-imagenet/)
#   capeval   CAPEval captions at MAX_NEW_TOKENS (default 2048) and their cap/loop counts,
#             as devtools/eval_tier_a.slurm writes them (judge separately, eval_capeval_judge.slurm)
# The commands are the SMA-65 Tillicum readout's score.sh, single path only, plus capeval.
# The checkpoint's model.safetensors must have <sha256>; the job stops before scoring otherwise.
# Outputs go to $OUT_ROOT/<arm>/ (default /gpfs/scrubbed/jiawei/svlm-midswitch-arm/eval).
set -euo pipefail
ARM=${1:?arm}
CHECKPOINT=${2:?checkpoint}
SHA=${3:?model.safetensors sha256}
PARTS=${4:?parts}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
OUT=${OUT_ROOT:-/gpfs/scrubbed/jiawei/svlm-midswitch-arm/eval}/$ARM
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-2048}
# LIMIT=<n> captions only the first n CAPEval images (the anchor check, README).
LIMIT_ARGS=()
[[ -z "${LIMIT:-}" ]] || LIMIT_ARGS=(--limit "$LIMIT")
mkdir -p "$OUT"
actual=$(sha256sum "$CHECKPOINT/model.safetensors" | cut -d' ' -f1)
if [[ "$actual" != "$SHA" ]]; then
  echo "[score] $CHECKPOINT/model.safetensors sha256 $actual, expected $SHA" >&2
  exit 3
fi
echo "$ARM $CHECKPOINT sha256 $actual commit $(git -C "$REPO" rev-parse HEAD) dirty $(git -C "$REPO" status --porcelain | wc -l)" > "$OUT/checkpoint-$SLURM_JOB_ID.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$OUT/checkpoint-$SLURM_JOB_ID.txt"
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
        "$OUT/coco1000.json" --allow-unverified-overlap --workers 1 ;;
    recap)
      timed recap256 env VLM_DISABLE_CUDNN_SDPA=1 python -u devtools/read_shock_score.py \
        --checkpoint "$CHECKPOINT" --eval-dir "$VLM_BENCHMARKS/evalset-recap256" \
        --output "$OUT/recap256.jsonl" ;;
    pope_sc)
      timed pope_sugarcrepe python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
        --output-dir "$OUT/likelihood" --tasks pope,sugarcrepe --period-free --workers 1 ;;
    imagenet)
      timed imagenet python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
        --output-dir "$OUT/likelihood-imagenet" --tasks imagenet100_zeroshot --workers 1 ;;
    capeval)
      # The MATH backend and the original full-caption protocol, as eval_tier_a.slurm runs them.
      timed capeval-captions python -u -c 'import runpy, torch
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    runpy.run_path("devtools/eval_capeval_caption.py", run_name="__main__")' \
        --checkpoint "$CHECKPOINT" \
        --images-dir "$VLM_BENCHMARKS/CAPEval/data/image" \
        --checklist-jsonl "$VLM_BENCHMARKS/CAPEval/data/checklist.jsonl" \
        --output "$OUT/capeval-captions.json" --max-new-tokens "$MAX_NEW_TOKENS" "${LIMIT_ARGS[@]}"
      timed caption-stats python -u devtools/eval_stats.py caption-stats \
        "$OUT/capeval-captions.json" --checkpoint "$CHECKPOINT" \
        --max-new-tokens "$MAX_NEW_TOKENS" --output "$OUT/capeval-caption-stats.json" ;;
    *) echo "unknown part $part" >&2; exit 2 ;;
  esac
done
echo "[score] $ARM $PARTS finished $(date --iso-8601=seconds)"
