#!/usr/bin/env bash
#SBATCH --job-name=pope-period-free
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
# Score POPE (and SugarCrepe) with and without the closing period on one checkpoint (README, Run):
#   REPO=<frozen checkout> devtools/submit.sh eval --time=<t> \
#     experiments/2026-11-15-pope-period-free/score.sh <arm> <checkpoint> <single|two_pass> <sha256> [tasks]
# The same likelihood_suite.py call as experiments/2026-11-10-sma65-tillicum-readout/score.sh's
# pope_sc part; [tasks] is its --tasks list (default pope; also sugarcrepe or pope,sugarcrepe).
# The checkpoint's model.safetensors must have <sha256>; the job stops before scoring otherwise.
# A <checkpoint> of the form azure:<run> fetches that thesis-controls run's checkpoint-22667
# from Azure into the job's node-local $TMPDIR first (fetch_final.py, every file checked
# against the committed return record), so no copy lands on GPFS.
# Outputs go to $OUT_ROOT/<arm>/likelihood (default /gpfs/scrubbed/jiawei/svlm-pope-period-free/eval).
set -euo pipefail
ARM=${1:?arm}
CHECKPOINT=${2:?checkpoint}
MODE=${3:?single or two_pass}
SHA=${4:?model.safetensors sha256}
TASKS=${5:-pope}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} TOKENIZERS_PARALLELISM=false VLM_EVAL_WORKERS=1
OUT=${OUT_ROOT:-/gpfs/scrubbed/jiawei/svlm-pope-period-free/eval}/$ARM
mkdir -p "$OUT"
if [[ "$CHECKPOINT" == azure:* ]]; then
  RUN=${CHECKPOINT#azure:}
  LOCAL=${TMPDIR:-/tmp}/pope-period-free-$SLURM_JOB_ID
  df -h "${TMPDIR:-/tmp}"
  vlm_load_secrets AZURE_SAS_TOKEN
  trap 'rm -rf "$LOCAL"' EXIT
  python -u experiments/2026-11-15-pope-period-free/fetch_final.py devtools \
    experiments/2026-11-07-thesis-controls/results "$LOCAL" "$RUN"
  CHECKPOINT=$LOCAL/$RUN/checkpoint-22667
fi
actual=$(sha256sum "$CHECKPOINT/model.safetensors" | cut -d' ' -f1)
if [[ "$actual" != "$SHA" ]]; then
  echo "[score] $CHECKPOINT/model.safetensors sha256 $actual, expected $SHA" >&2
  exit 3
fi
echo "$ARM $CHECKPOINT $MODE sha256 $actual commit $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)" > "$OUT/checkpoint-$SLURM_JOB_ID.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$OUT/checkpoint-$SLURM_JOB_ID.txt"
PATH_ARGS=()
[[ "$MODE" == single ]] || PATH_ARGS=(--self-distill-path "$MODE")
start=$SECONDS
python -u devtools/likelihood_suite.py --checkpoint "$CHECKPOINT" \
  --output-dir "$OUT/likelihood" --tasks "$TASKS" --period-free --workers 1 "${PATH_ARGS[@]}"
printf '%s\t%s\t%s\n' "$TASKS" "$((SECONDS - start))" "$SLURM_JOB_ID" >> "$OUT/timings.tsv"
echo "[score] $ARM finished $(date --iso-8601=seconds)"
