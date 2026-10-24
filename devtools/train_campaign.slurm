#!/usr/bin/env bash
#SBATCH --job-name=campaign-train
#SBATCH --requeue
#SBATCH --time=24:00:00
# One training run of the campaign (docs/campaign-training.md). Submit it through
# devtools/campaign.py, which adds the slice of the model size (nodes, GPUs per node, CPUs,
# memory) from the cluster profile and the account, partition and QoS through
# devtools/submit.sh slice:
#   VLM_EXPERIMENT=<id> devtools/campaign.py submit <arm> --size <0.6b|1.7b|4b|8b> --seed <n> \
#     [--schedule cosine|wsd|wsd-<rung>] [--mode full|smoke|bench]
# The arguments are campaign.py's; `campaign.py plan` turns them into the run directory and
# the Hydra overrides inside the job, where the real slice is known and checked.
#
# A run longer than the job's time limit saves a full checkpoint VLM_STOP_MARGIN_MIN
# minutes (default 30) before the limit, stops, and requeues itself (AUTO_REQUEUE=0 turns
# that off); the requeued job resumes from that checkpoint. RETURN_CHECKPOINTS=1 uploads
# the finished run's checkpoints to Azure with devtools/checkpoint_return.py (VLM_EXPERIMENT
# and VLM_RUNNER set; the runbook's login-node upload records them in the spec either way).
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
source "$REPO/devtools/torchrun_slurm.sh"
cd "$REPO"
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME" DS_SKIP_CUDA_CHECK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export MSC_CACHE_DIR=${MSC_CACHE_DIR:-$VLM_SCRATCH/msc-cache/job-${SLURM_JOB_ID:-local}}
mkdir -p "$MSC_CACHE_DIR"
# Compiled-kernel caches of the throughput levers, off the home quota.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$VLM_SCRATCH/cache/triton} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$VLM_SCRATCH/cache/inductor}

PLAN=$(python devtools/campaign.py plan "$@")
eval "$PLAN"
if [[ "$CAMPAIGN_HUB_ONLINE" == 1 ]]; then
  # The streamed Stage-1 (dataset.type hf_stream_mix) reads its images from the Hub.
  export HF_HUB_OFFLINE=0
fi
OUT=$CAMPAIGN_OUT
echo "campaign: run=$CAMPAIGN_RUN config=$CAMPAIGN_CONFIG out=$OUT nodes=${SLURM_JOB_NUM_NODES:-1} nproc_per_node=$CAMPAIGN_NPROC"
source devtools/run_dir_guard.sh
if [[ "$CAMPAIGN_MODE" != full ]]; then
  # A smoke or bench run reuses its directory: it is scratch, never resumed.
  rm -rf "$OUT"/checkpoint-*
fi
guard_run_dir "$OUT" "$CAMPAIGN_MAX_STEPS"
if [[ "$CAMPAIGN_MODE" == smoke ]]; then
  export WANDB_MODE=${WANDB_MODE:-offline}  # keep smoke runs out of the team project
fi
vlm_wandb_env "$OUT" "$CAMPAIGN_RUN"
source devtools/launcher_provenance.sh
write_provenance "$OUT"
if [[ -n "$CAMPAIGN_SEGMENT_STEPS" ]]; then
  export VLM_SEGMENT_STEPS=$CAMPAIGN_SEGMENT_STEPS
fi
# Save and stop before the wall limit, so the requeued job resumes from a fresh checkpoint.
if [[ "$CAMPAIGN_MODE" == full && -n "${SLURM_JOB_ID:-}" ]]; then
  end=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null || true)
  if [[ "$end" =~ ^[0-9]{4}- ]]; then
    VLM_STOP_AT=$(($(date -d "$end" +%s) - 60 * ${VLM_STOP_MARGIN_MIN:-30}))
    export VLM_STOP_AT
    echo "campaign: saves and stops at $(date -d "@$VLM_STOP_AT" -Is) (job ends $end)"
  fi
fi

newest() { newest_checkpoint_step "$OUT"; }
train() {
  vlm_torchrun "$CAMPAIGN_NPROC" devtools/train_campaign.py -cn "$CAMPAIGN_CONFIG" "${CAMPAIGN_OVERRIDES[@]}" "$@"
}

if ((CAMPAIGN_PASSES > 1)); then
  # A second pass over the same samples: train to the pass boundary, then restart the
  # data stream from its first sample (energon's one-shot skip marker) and continue.
  boundary=$CAMPAIGN_PASS_STEPS
  # A smoke or bench run stops after its segment, so it gets one invocation per pass.
  invocations=0
  while :; do
    if [[ "$CAMPAIGN_MODE" != full ]] && ((invocations++ >= CAMPAIGN_PASSES)); then break; fi
    step=$(newest)
    pass=$(((step < 0 ? 0 : step) / boundary))
    ((pass < CAMPAIGN_PASSES)) || break
    if ((step == pass * boundary && pass > 0)) && [[ ! -e "$OUT/.pass-$pass-started" ]]; then
      touch "$OUT/.skip_energon_restore_once" "$OUT/.pass-$pass-started"
      echo "campaign: pass $((pass + 1)) restarts the data stream at step $step"
    fi
    VLM_SEGMENT_END_STEP=$(((pass + 1) * boundary)) train
    [[ $(newest) -gt $step ]] || break
    if [[ -n "${VLM_STOP_AT:-}" ]] && (($(date +%s) >= VLM_STOP_AT)); then break; fi
  done
else
  train
fi

step=$(newest)
if [[ "$CAMPAIGN_MODE" == bench ]]; then
  python devtools/campaign.py bench-summary "$OUT" --drop-weights
elif ((step >= CAMPAIGN_MAX_STEPS)); then
  echo "campaign: finished at step $step"
  if [[ "${RETURN_CHECKPOINTS:-0}" == 1 && "$CAMPAIGN_MODE" == full ]]; then
    vlm_load_secrets AZURE_SAS_TOKEN
    python devtools/checkpoint_return.py upload "${VLM_EXPERIMENT:?}" "$CAMPAIGN_RUN" "$OUT"
  fi
elif [[ "$CAMPAIGN_MODE" == full && "${AUTO_REQUEUE:-1}" == 1 && -n "${VLM_STOP_AT:-}" ]] && (($(date +%s) >= VLM_STOP_AT)); then
  echo "campaign: stopped at step $step before the wall limit; requeuing to continue"
  scontrol requeue "$SLURM_JOB_ID"
fi
