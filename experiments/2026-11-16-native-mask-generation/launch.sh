#!/usr/bin/env bash
# E1-gen: submit the four arms, one MIG slice each, and chain each one's judge.
#
#   REPO=$PWD bash experiments/2026-11-16-native-mask-generation/launch.sh <run dir> [log dir]
#
# Two models x two conditions. Each GPU job writes that arm's CAPEval captions, their
# cap and looping counts, and its ReCap-256 rows; the judge job that follows it on
# --dependency=afterok runs the committed Azure judge three times over those captions.
# A condition whose captions are already complete is skipped, so a rerun fills what is
# missing. Prints the job ids for the README.
set -euo pipefail
RUN=${1:?usage: launch.sh <run dir> [log dir]}
LOGS=${2:-$(dirname "$RUN")/logs}
REPO=${REPO:-$PWD}
mkdir -p "$RUN" "$LOGS"
PASSES=${PASSES:-3}

for ARM in n-dist p; do
  # P runs two passes per forward, so it gets the longer wall clock.
  TIME=10:00:00; [[ "$ARM" != p ]] || TIME=16:00:00
  for ENTRY in "intact none" "p14 prefix:14"; do
    read -r LABEL CUT <<< "$ENTRY"
    OUTDIR=$RUN/$ARM/$LABEL
    GPU=""
    if [[ -f "$OUTDIR/capeval-caption-stats.json" && -f "$OUTDIR/recap256.jsonl" ]]; then
      echo "skip $ARM $LABEL (already generated and scored)"
    else
      GPU=$(REPO=$REPO OUT=$RUN devtools/submit.sh eval --qos=normal --time="$TIME" \
        --job-name="nmg-$ARM-$LABEL" --output="$LOGS/%x-%j.out" \
        experiments/2026-11-16-native-mask-generation/run.sh "$ARM" "$LABEL" "$CUT" \
        captions recap | awk '{print $NF}')
      echo "  - {id: $GPU, arm: $ARM, cut: $CUT, kind: captions+recap}"
    fi
    if [[ -f "$OUTDIR/judge/pass-$PASSES/verdicts.jsonl" ]]; then
      echo "skip $ARM $LABEL judge (already judged)"
      continue
    fi
    DEP=(); [[ -z "$GPU" ]] || DEP=(--dependency="afterok:$GPU")
    JUDGE=$(CAPTIONS=$OUTDIR/capeval-captions.json \
      MODEL_NAME="nmg-$ARM-$LABEL" OUTPUT_DIR=$OUTDIR/judge PASSES=$PASSES WORKERS=8 \
      REPO=$REPO devtools/submit.sh api --time=06:00:00 "${DEP[@]}" \
      --job-name="nmg-judge-$ARM-$LABEL" --output="$LOGS/%x-%j.out" \
      devtools/eval_capeval_judge.slurm | awk '{print $NF}')
    echo "  - {id: $JUDGE, arm: $ARM, cut: $CUT, kind: judge}"
  done
done
