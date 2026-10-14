#!/usr/bin/env bash
# Tier-B benchmarks of one instruct (SFT-probe) checkpoint with one command
# (docs/evaluation-harnesses.md#tier-b), submitted through devtools/submit.sh:
#
#   devtools/eval_tier_b.sh <checkpoint> <output dir> [--arm <name>] [--after <job id>]
#                           [sbatch options for the benchmark jobs...]
#
# Three eval-shape jobs run devtools/s2_bench_eval.slurm (lmms-eval v0.7.2 in VLM_EVAL_VENV)
# on POPE, MMVP, MMStar, VMCBench and CV-Bench (2D and 3D), once with the real images,
# once with gray images and once with another item's image; each appends a row to
# <output dir>/campaign.jsonl. A last API-shape job writes <output dir>/tier_b.json with
# every metric per condition and R0 = intact minus swapped accuracy.
# TASKS overrides the task list, LIMIT=<n> smokes n items per task. Prints the job ids for
# the spec's `jobs:` list; collect <output dir> with `experiments.py collect` afterwards.
set -euo pipefail
usage="usage: devtools/eval_tier_b.sh <checkpoint> <output dir> [--arm A] [--after JOB] [sbatch options...]"
CHECKPOINT=${1:?$usage}
OUTPUT_DIR=${2:?$usage}
shift 2
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARM="" AFTER=() OPTIONS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) ARM=$2; shift 2 ;;
    --after) AFTER=(--dependency="afterok:$2"); shift 2 ;;
    *) OPTIONS+=("$1"); shift ;;
  esac
done
CHECKPOINT=$(realpath -m "$CHECKPOINT")
OUTPUT_DIR=$(realpath -m "$OUTPUT_DIR")
ARM=${ARM:-$(basename "$(dirname "$CHECKPOINT")")}
STEP=${CHECKPOINT##*checkpoint-}
export TASKS=${TASKS:-vmcbench,pope,mmvp,mmstar,cv_bench_2d,cv_bench_3d}
export OUT_ROOT=$OUTPUT_DIR CAMPAIGN_JSONL=$OUTPUT_DIR/campaign.jsonl CKPT=$CHECKPOINT ARM
mkdir -p "$OUTPUT_DIR"
JOBS=()
for condition in intact blank swapped; do
  JOB=$(IMAGE_CONDITION=$condition "$HERE/submit.sh" eval --parsable "${AFTER[@]}" "${OPTIONS[@]}" \
    --job-name="tier-b-$condition" "$HERE/s2_bench_eval.slurm")
  JOBS+=("$JOB")
  echo "  - {id: $JOB, arm: $ARM, kind: bench-$condition}"
done
DEPENDENCY=$(IFS=:; echo "afterany:${JOBS[*]}")
SUMMARY=$("$HERE/submit.sh" api --parsable --dependency="$DEPENDENCY" --time=00:10:00 \
  --wrap "cd '$(dirname "$HERE")' && source \"\$VLM_VENV/bin/activate\" && python -u devtools/s2_collect.py --r0-from '$OUTPUT_DIR/campaign.jsonl' --arm '$ARM' --step '$STEP' --output '$OUTPUT_DIR/tier_b.json'")
echo "  - {id: $SUMMARY, arm: $ARM, kind: bench-summary}"
