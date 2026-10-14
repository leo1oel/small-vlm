#!/usr/bin/env bash
#SBATCH --job-name=portal-init
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# PORTAL closed-form initial weights for one campaign arm on one GPU (devtools/portal_init.py).
# Submit it through devtools/campaign.py, which passes the arm, size and inputs as for a run:
#   devtools/campaign.py portal <arm> --size 0.6b --target connector|kv|stem-kv|reader-o --out <file>
# PORTAL_TARGET, PORTAL_OUT, PORTAL_IMAGES, PORTAL_RANK, PORTAL_KV_RANK and PORTAL_BASE
# (an init_state to merge over) come from the environment campaign.py sets.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME" DS_SKIP_CUDA_CHECK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1
export MSC_CACHE_DIR=${MSC_CACHE_DIR:-$VLM_SCRATCH/msc-cache/job-${SLURM_JOB_ID:-local}}
vlm_load_secrets || true
PLAN=$(python devtools/campaign.py plan "$@" --mode smoke)
eval "$PLAN"
mkdir -p "$(dirname "$PORTAL_OUT")"
source devtools/launcher_provenance.sh
write_provenance "$(dirname "$PORTAL_OUT")"
# One sample per microbatch (no padding in the moments), single process, no DeepSpeed.
python devtools/portal_init.py --target "${PORTAL_TARGET:?}" --out "$PORTAL_OUT" \
  --images "${PORTAL_IMAGES:-1024}" --rank "${PORTAL_RANK:-512}" --kv-rank "${PORTAL_KV_RANK:-128}" \
  ${PORTAL_BASE:+--base-init-state "$PORTAL_BASE"} \
  -cn "$CAMPAIGN_CONFIG" "${CAMPAIGN_OVERRIDES[@]}" \
  dataset.batch_token_budget=1 trainer.report_to=none trainer.deepspeed=null \
  "trainer.output_dir=$(dirname "$PORTAL_OUT")/portal-run" "hydra.run.dir=$(dirname "$PORTAL_OUT")/portal-run/hydra"
