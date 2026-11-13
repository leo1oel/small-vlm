#!/usr/bin/env bash
#SBATCH --job-name=p-early-read-smoke
# Smoke of the P early-read arms in one allocation of one GPU: each of P (the reference at
# the same shape), A and M trains STEPS optimizer steps through the campaign launcher, on
# the real recipe (Stage-1 transplant, encoder-recap data, full schedule horizon) at the
# one-GPU smoke slice (GA 2 x 8,000 tokens), and saves its last step. Submit from the
# repository root:
#   VLM_RUNS_ROOT=<scratch> VLM_EXPERIMENT=2026-11-10-p-early-read-arms devtools/submit.sh slice \
#     --gpus=h200:1 --cpus-per-task=8 --mem=120G --qos=debug --time=00:59:00 \
#     experiments/2026-11-10-p-early-read-arms/smoke.sh [STEPS] [ARM...]
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
STEPS=${1:-300}
shift || true
ARMS=("$@")
((${#ARMS[@]})) || ARMS=(n-twopass n-twopass-cut14 n-twopass-insert14)
cd "$REPO"
for arm in "${ARMS[@]}"; do
  echo "smoke: $arm, $STEPS steps, $(date -Is)"
  VLM_ARM=$arm bash devtools/train_campaign.slurm "$arm" --size 0.6b --seed 42 --mode smoke \
    --steps "$STEPS"
  echo "smoke: $arm done, $(date -Is)"
done
