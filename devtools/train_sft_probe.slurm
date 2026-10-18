#!/usr/bin/env bash
#SBATCH --job-name=sft-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
# The tier-B instruct-SFT probe (report E1.3): one epoch of Honey-Data-1M (Open-Bee, 108
# shards, 1,072,111 samples, streamed from Azure) from a finished Stage-2 caption
# checkpoint, with the Qwen chat template (qwen_2_5) and the same recipe for every arm:
# full fine-tuning at LR 2e-5, cosine, fp32 master weights, the arm's own Stage-2 config
# and token budget. Then evaluate the result with devtools/eval_tier_b.sh.
#   SFT_ROOT=$VLM_RUNS_ROOT/<id> VLM_EXPERIMENT=<id> VLM_ARM=<arm> \
#     devtools/submit.sh train devtools/train_sft_probe.slurm <stage-2 config> <stage-2 checkpoint> <smoke|full>
# <stage-2 config> is the Hydra config (-cn) the checkpoint trained with: loading a
# checkpoint requires the run config to describe the same structure. The run goes to
# $SFT_ROOT/<arm>/sft-<mode>.
#   smoke  SFT_SMOKE_STEPS (default 20) steps, then prints the measured samples per step
#          and the step count of one epoch on 4 ranks; NPROC=1 with --gpus=1 runs it on
#          one GPU under a short QoS, and SFT_SMOKE_BUDGET=<tokens> lowers the per-rank
#          token budget to fit a small GPU (the estimate is then rougher)
#   full   SFT_MAX_STEPS steps on 4 ranks: one epoch, 1,072,111 samples divided by the
#          samples per optimizer step (the smoke prints the estimate; W&B samples_seen
#          is the exact ledger)
# HONEY_WDS=$VLM_DATASETS/Honey-Data-1M/train-wds reads a local copy instead of the Azure
# stream (fetch_azure_assets.py --only honey-data-1m downloads it, 396 GB).
# SFT_OVERRIDES adds Hydra overrides. An arm trained with retention keeps its retention
# term during the probe: a checkpoint loads only under its own structure, and the config
# refuses a zero continued-distillation weight; the factorial's arms are all CE-only.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
ROOT=${SFT_ROOT:?set SFT_ROOT to the experiment directory}
CONFIG=${1:?stage-2 config name}
CHECKPOINT=${2:?stage-2 checkpoint}
MODE=${3:?smoke|full}
HONEY_SAMPLES=1072111
ARM=${VLM_ARM:-$(basename "$(dirname "$CHECKPOINT")")}
NPROC=${NPROC:-4}
OUTPUT="$ROOT/$ARM/sft-$MODE"
# Multi-turn chats run longer than captions; the top bucket is the 4096-token sequence cap.
OVERRIDES=('dataset.length_buckets=[512,768,1024,1536,2304,4096]')
BUDGET_SCALE=1
case "$MODE" in
  smoke)
    STEPS=${SFT_SMOKE_STEPS:-20}
    if [[ -n "${SFT_SMOKE_BUDGET:-}" ]]; then
      OVERRIDES=("dataset.batch_token_budget=$SFT_SMOKE_BUDGET" 'dataset.length_buckets=[512,768,1024,1536,2048]')
      BUDGET_SCALE=$(python3 -c "print(8000 / $SFT_SMOKE_BUDGET)")
    fi
    ;;
  full)
    STEPS=${SFT_MAX_STEPS:?set SFT_MAX_STEPS: one epoch in optimizer steps (the smoke prints it)}
    if [[ "$NPROC" != 4 ]]; then
      echo "a full SFT probe needs 4 ranks (NPROC=$NPROC): the effective batch is part of the recipe" >&2
      exit 2
    fi
    ;;
  *) exit 2 ;;
esac
cd "$REPO"
[[ -f "$CHECKPOINT/config.json" ]] || { echo "not a checkpoint: $CHECKPOINT" >&2; exit 2; }
CHECKPOINT=$(cd "$CHECKPOINT" && pwd)
source devtools/run_dir_guard.sh
guard_run_dir "$OUTPUT" "$STEPS"
mkdir -p "$OUTPUT" "$ROOT/wandb"
vlm_load_modules
vlm_load_secrets AZURE_SAS_TOKEN WANDB_API_KEY
export PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
# Stream with the 8 MB cache lines that keep up with training (docs/clusters/data.md).
export MSC_CONFIG=${MSC_CONFIG:-$REPO/src/vlm/data/msc_config_wds.yaml}
vlm_wandb_env "$ROOT/wandb" "$ARM-sft-$MODE"
source "$VLM_VENV/bin/activate"
source devtools/launcher_provenance.sh
write_provenance "$OUTPUT"
read -r -a EXTRA <<<"${SFT_OVERRIDES:-}"
torchrun --standalone --nproc_per_node="$NPROC" devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  dataset.name=honey-data-1m-sft \
  "dataset.wds_path=${HONEY_WDS:-yiming/Honey-Data-1M/train-wds}" \
  dataset.conversation_kind=instruct dataset.strip_empty_think=true \
  dataset.shuffle_buffer_size=2000 dataset.max_samples_per_sequence=100 \
  trainer.version=qwen_2_5 "trainer.from_pretrained=$CHECKPOINT" \
  trainer.resume_from_checkpoint=null "trainer.max_steps=$STEPS" \
  "trainer.save_steps=$((STEPS < 1000 ? STEPS : 1000))" "trainer.milestone_save_steps=[$STEPS]" \
  trainer.warmup_steps=0.03 trainer.lr_scheduler_type=cosine \
  trainer.learning_rate.language_model_learning_rate=2e-5 \
  trainer.learning_rate.connector_learning_rate=2e-5 \
  trainer.learning_rate.visual_encoder_learning_rate=2e-5 trainer.learning_rate.default_lr=2e-5 \
  "trainer.output_dir=$OUTPUT" "trainer.run_name=$WANDB_NAME" "hydra.run.dir=$OUTPUT/hydra" \
  "${OVERRIDES[@]}" "${EXTRA[@]}" 2>&1 | tee "$OUTPUT/train-${SLURM_JOB_ID:-local}.log"
# Refuse a run whose trainable parameters were not stored in fp32: the trainer logs this
# line after promoting every bf16 trainable parameter (none when the checkpoint is fp32).
grep -E "AMP parameter storage: promoted [0-9]+ trainable" "$OUTPUT/train-${SLURM_JOB_ID:-local}.log"
if [[ "$MODE" == smoke ]]; then
  python - "$OUTPUT" "$NPROC" "$HONEY_SAMPLES" "$BUDGET_SCALE" <<'PY'
import json, math, sys
from pathlib import Path

output, ranks, samples = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
scale = float(sys.argv[4])  # full per-rank budget (8,000 tokens at 0.6B) / the smoke's
states = sorted(output.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
logs = [e for e in json.loads(states[-1].read_text())["log_history"] if "samples_seen" in e]
if not logs:
    sys.exit("no samples_seen in the trainer log; read it from W&B instead")
per_step = logs[-1]["samples_seen"] / logs[-1]["step"]
full = per_step * scale * 4 / ranks
print(f"[sft-probe] smoke: {per_step:.1f} samples per step on {ranks} rank(s)")
print(f"[sft-probe] full run on 4 ranks: about {full:.0f} samples per step, "
      f"SFT_MAX_STEPS={math.ceil(samples / full)} for one epoch of {samples} samples")
PY
fi
