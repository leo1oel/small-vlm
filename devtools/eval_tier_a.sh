#!/usr/bin/env bash
# Every tier-A measurement of one checkpoint with one command (docs/evaluation-harnesses.md
# #tier-a), submitted through devtools/submit.sh with the cluster profile's job shapes:
#
#   devtools/eval_tier_a.sh <checkpoint> <output dir> [--name <id>-<arm>] [--milestone]
#                           [--attentive] [--after <job id>] [sbatch options for the GPU jobs...]
#
# Final checkpoints (the default) get four jobs:
#   scores    eval shape   COCO-1000, ReCap-256, likelihood suite, geometry, centroid probe
#   captions  eval shape   CAPEval captions at MAX_NEW_TOKENS (default 2048) + cap/loop counts
#   judge     api shape    PASSES (default 3) judge passes of the captions, after `captions`
#   summary   api shape    eval_stats.py summarize -> <output dir>/tier_a.json, after all
# --milestone runs the cheap milestone subset in one GPU job instead (no CAPEval, no
# likelihood suite), --attentive adds the one-epoch ImageNet attentive probe on the training
# shape (into <output dir>/imagenet-attentive-probe), and --after makes every job wait for
# a job (for example the training run that writes the checkpoint).
# Remaining options go to sbatch for the GPU jobs (e.g. --qos=debug --time=01:00:00);
# SELF_DISTILL_PATH=two_pass evaluates a self-distilled checkpoint's two-pass path in every
# benchmark (eval_tier_a.slurm; geometry and the centroid probe are skipped).
# LIMIT=<n> smokes every measurement on n items. Prints one line per job for the spec's
# `jobs:` list, then collect the results with
#   uv run --no-sync python devtools/experiments.py collect <id> <arm> <output dir>
set -euo pipefail
usage="usage: devtools/eval_tier_a.sh <checkpoint> <output dir> [--name N] [--milestone] [--attentive] [--after JOB] [sbatch options...]"
CHECKPOINT=${1:?$usage}
OUTPUT_DIR=${2:?$usage}
shift 2
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME="" MILESTONE="" ATTENTIVE="" AFTER=() GPU_OPTIONS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME=$2; shift 2 ;;
    --milestone) MILESTONE=1; shift ;;
    --attentive) ATTENTIVE=1; shift ;;
    --after) AFTER=(--dependency="afterok:$2"); shift 2 ;;
    *) GPU_OPTIONS+=("$1"); shift ;;
  esac
done
[[ -d "$CHECKPOINT" || ${#AFTER[@]} -gt 0 ]] || { echo "no checkpoint $CHECKPOINT" >&2; exit 2; }
CHECKPOINT=$(realpath -m "$CHECKPOINT")
OUTPUT_DIR=$(realpath -m "$OUTPUT_DIR")
NAME=${NAME:-$(basename "$(dirname "$CHECKPOINT")")-$(basename "$CHECKPOINT")}
mkdir -p "$OUTPUT_DIR"
# submit.sh passes sbatch options only before the launcher, so every call puts them first.
gpu_job() {
  "$HERE/submit.sh" eval --parsable "${AFTER[@]}" "${GPU_OPTIONS[@]}" \
    "$HERE/eval_tier_a.slurm" "$CHECKPOINT" "$OUTPUT_DIR" "$1"
}
JOBS=()
if [[ -n "$MILESTONE" ]]; then
  MILE=$(gpu_job milestone)
  JOBS+=("$MILE")
  echo "  - {id: $MILE, kind: eval-milestone}"
else
  SCORES=$(gpu_job scores)
  CAPTIONS=$(gpu_job captions)
  JUDGE=$(CAPTIONS=$OUTPUT_DIR/capeval-captions.json MODEL_NAME=$NAME OUTPUT_DIR=$OUTPUT_DIR/judge \
    "$HERE/submit.sh" api --parsable --dependency="afterok:$CAPTIONS" "$HERE/eval_capeval_judge.slurm")
  JOBS+=("$SCORES" "$CAPTIONS" "$JUDGE")
  echo "  - {id: $SCORES, kind: eval-scores}"
  echo "  - {id: $CAPTIONS, kind: eval-captions}"
  echo "  - {id: $JUDGE, kind: judge}"
fi
if [[ -n "$ATTENTIVE" ]]; then
  PROBE=$("$HERE/submit.sh" train --parsable "${AFTER[@]}" "$HERE/eval_imagenet_attentive_probe.slurm" \
    "$CHECKPOINT" "$OUTPUT_DIR/imagenet-attentive-probe")
  JOBS+=("$PROBE")
  echo "  - {id: $PROBE, kind: attentive-probe}"
fi
DEPENDENCY=$(IFS=:; echo "afterany:${JOBS[*]}")
SUMMARY=$("$HERE/submit.sh" api --parsable --dependency="$DEPENDENCY" --time=00:20:00 \
  --wrap "cd '$(dirname "$HERE")' && source \"\$VLM_VENV/bin/activate\" && PYTHONPATH=src:devtools python -u devtools/eval_stats.py summarize '$OUTPUT_DIR'")
echo "  - {id: $SUMMARY, kind: eval-summary}"
