#!/usr/bin/env bash
# Launch the PT1/PT2 step-0 tests from a checkout at the approved commit:
#   experiments/2026-10-14-p0-portal-step0-tests/run.sh submit    # 35 MIG jobs, chained with afterok
#   experiments/2026-10-14-p0-portal-step0-tests/run.sh summary   # login node, after them
# Every job id is printed as "<kind> <arm> <id>" for the spec's jobs list.
set -euo pipefail
ID=2026-10-14-p0-portal-step0-tests
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/$ID
export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=$ID
ARMS=(x-sig x-dist x-none n-dist n-none)
declare -A TARGET=([x-sig]=connector [x-dist]=connector [x-none]=connector [n-dist]=kv [n-none]=stem-kv)
py() { PYTHONPATH="$REPO/src:$REPO/devtools" uv run --no-sync python "$@"; }
job() { "$REPO/devtools/submit.sh" eval --parsable "$@"; }
case "${1:?submit or summary}" in
  submit)
    mkdir -p "$ROOT/portal"
    for arm in "${ARMS[@]}"; do
      portal=$(py "$REPO/devtools/campaign.py" portal "$arm" --size 0.6b --seed 42 \
        --target "${TARGET[$arm]}" --out "$ROOT/portal/$arm.safetensors" \
        --sbatch=--parsable --sbatch=--time=02:00:00 --sbatch=--job-name="pt-portal-$arm")
      echo "portal $arm $portal"
      for init in baseline portal; do
        out=$ROOT/$arm-$init
        extra=("trainer.output_dir=$out")
        deps=()
        if [[ $init == portal ]]; then
          extra+=("model.init_state=$ROOT/portal/$arm.safetensors")
          deps=(--dependency="afterok:$portal")
        fi
        step0=$(job "${deps[@]}" --time=00:45:00 --job-name="pt-step0-$arm-$init" \
          "$REPO/devtools/campaign_step0.slurm" "$arm" --size 0.6b --seed 42 -- "${extra[@]}")
        echo "step0 $arm-$init $step0"
        score=$(job --dependency="afterok:$step0" --time=00:45:00 --job-name="pt-recap-$arm-$init" \
          "$REPO/devtools/analysis_job.slurm" "$out" read_shock_score.py \
          --checkpoint "$out/checkpoint-0" --eval-dir "$VLM_BENCHMARKS/evalset-recap256" \
          --output "$out/recap256.jsonl" --conditions image,text_only,shuffled)
        echo "recap $arm-$init $score"
        geometry=$(job --dependency="afterok:$step0" --time=00:45:00 --job-name="pt-geometry-$arm-$init" \
          "$REPO/devtools/analysis_job.slurm" "$out" geometry_eval.py \
          --checkpoint "$out/checkpoint-0" --output-dir "$out" --tasks geometry --limit 256)
        echo "geometry $arm-$init $geometry"
      done
    done
    ;;
  summary)
    cd "$REPO"
    OMP_NUM_THREADS=1 py "experiments/$ID/summarize.py" "$ROOT" "${ARMS[@]}"
    ;;
esac
