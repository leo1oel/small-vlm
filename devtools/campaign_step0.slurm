#!/usr/bin/env bash
#SBATCH --job-name=campaign-step0
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=01:00:00
# The step-0 model (checkpoint-0) of one campaign arm, on one GPU (devtools/save_step0.py):
#   devtools/submit.sh eval devtools/campaign_step0.slurm <arm> --size 0.6b --seed 42 \
#     -- trainer.output_dir=<dir> [model.init_state=<file>] [other Hydra overrides]
# The arm's smoke plan supplies the config and overrides; the output directory, a
# milestone at step 0 and no logging replace the plan's own.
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
ARGS=() EXTRA=()
while [[ $# -gt 0 && $1 != -- ]]; do ARGS+=("$1"); shift; done
[[ $# -eq 0 ]] || { shift; EXTRA=("$@"); }
OUT=
for item in "${EXTRA[@]}"; do [[ $item != trainer.output_dir=* ]] || OUT=${item#trainer.output_dir=}; done
[[ -n $OUT ]] || { echo "pass -- trainer.output_dir=<dir>" >&2; exit 2; }
PLAN=$(python devtools/campaign.py plan --mode smoke "${ARGS[@]}")
eval "$PLAN"
KEPT=()
for item in "${CAMPAIGN_OVERRIDES[@]}"; do
  case $item in
    trainer.milestone_save_steps=* | trainer.output_dir=* | trainer.run_name=* | hydra.run.dir=*) ;;
    *) KEPT+=("$item") ;;
  esac
done
mkdir -p "$OUT"
source devtools/launcher_provenance.sh
write_provenance "$OUT"
python devtools/save_step0.py -cn "$CAMPAIGN_CONFIG" "${KEPT[@]}" \
  "trainer.milestone_save_steps=[0]" trainer.report_to=none trainer.deepspeed=null \
  "trainer.run_name=step0-$(basename "$OUT")" "hydra.run.dir=$OUT/hydra" "${EXTRA[@]}"
