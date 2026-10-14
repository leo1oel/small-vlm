#!/usr/bin/env bash
#SBATCH --job-name=precision-eval
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=06:00:00
# COCO-1000 held-out scoring, then CAPEval captions (MATH SDPA, greedy), of one checkpoint
# on one GPU, with checkpoint hashes and environment provenance in OUTPUT_DIR:
#   devtools/submit.sh eval devtools/eval_precision_control.slurm <checkpoint> <output dir>
# MAX_NEW_TOKENS (default 1024) is the CAPEval caption cap; LIMIT=<n> scores only the
# first n COCO-1000 images and CAPEval captions, for a smoke run.
set -euo pipefail
CHECKPOINT=${1:?checkpoint path}
OUTPUT_DIR=${2:?evaluation output directory}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
# VLM_VENV selects the library env, built from uv.lock (the cluster profile's default);
# a campaign begun on an older env sets VLM_VENV to that env to continue on it.
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
LIMIT_ARGS=()
[[ -z "${LIMIT:-}" ]] || LIMIT_ARGS=(--limit "$LIMIT")
mkdir -p "$OUTPUT_DIR"
# Hash every *config.json: native checkpoints carry preprocessor_config.json but
# external-encoder checkpoints only processor_config.json.
sha256sum "$CHECKPOINT"/*.safetensors "$CHECKPOINT"/*config.json > "$OUTPUT_DIR/checkpoint-sha256.txt"
source devtools/launcher_provenance.sh
write_provenance "$OUTPUT_DIR"
python -u devtools/paper_heldout_score.py "$CHECKPOINT" \
  "$VLM_COCO1000" "$OUTPUT_DIR/coco1000.json" \
  --allow-unverified-overlap "${LIMIT_ARGS[@]}"
# All four captions use the same math backend and the original full-caption
# protocol, not first-paragraph truncation or a different prompt.
python -u -c 'import runpy, torch
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    runpy.run_path("devtools/eval_capeval_caption.py", run_name="__main__")' \
  --checkpoint "$CHECKPOINT" \
  --images-dir "$VLM_BENCHMARKS/CAPEval/data/image" \
  --checklist-jsonl "$VLM_BENCHMARKS/CAPEval/data/checklist.jsonl" \
  --output "$OUTPUT_DIR/capeval-captions.json" --max-new-tokens "$MAX_NEW_TOKENS" "${LIMIT_ARGS[@]}"
