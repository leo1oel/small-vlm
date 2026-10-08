#!/usr/bin/env bash
#SBATCH --job-name=transplant-caption
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
# normal QoS caps each allocation at 24h. Full 1k-step checkpoints make an
# interrupted allocation resumable without requesting an unschedulable walltime.
#SBATCH --time=23:45:00
#SBATCH --requeue
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-transplant-caption/slurm-%j.out
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-transplant-caption/slurm-%j.out

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
RUN_ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
RUN_DIR="${CAPTION_RUN_DIR:-$RUN_ROOT/caption-siglip2-naflex-arm-c-1m}"
MODE="${CAPTION_RUN_MODE:-train}"
CONFIG_NAME="${CAPTION_CONFIG_NAME:-exp-native-qwen3-siglip2-naflex-arm-c-vlm-s1}"
TOKEN_BUDGET="${CAPTION_TOKEN_BUDGET:-16000}"
MAX_STEPS="${CAPTION_MAX_STEPS:-17000}"
GRADIENT_ACCUMULATION_STEPS="${CAPTION_GRADIENT_ACCUMULATION_STEPS:-1}"
TRAINER_RUN_NAME="${CAPTION_TRAINER_RUN_NAME:-native-qwen3-siglip2-naflex-arm-c-vlm-s1}"
FROM_PRETRAINED="${CAPTION_FROM_PRETRAINED:-null}"
PROBE_JOB_ID="${CAPTION_PROBE_JOB_ID:-}"
CONTINUE_DISTILL="${CAPTION_CONTINUE_DISTILL:-false}"
DISTILL_WEIGHT="${CAPTION_DISTILL_WEIGHT:-1.0}"
FREEZE_VISUAL_FFN="${CAPTION_FREEZE_VISUAL_FFN:-false}"
VISUAL_ALIGNMENT_ONLY="${CAPTION_VISUAL_ALIGNMENT_ONLY:-false}"
VISUAL_ALIGNMENT_PRESERVE_LAYERS="${CAPTION_VISUAL_ALIGNMENT_PRESERVE_LAYERS:-0}"
VISUAL_RESIDUAL_BRIDGE="${CAPTION_VISUAL_RESIDUAL_BRIDGE:-false}"
VISUAL_RESIDUAL_BRIDGE_LAYER="${CAPTION_VISUAL_RESIDUAL_BRIDGE_LAYER:-15}"
VISUAL_RESIDUAL_BRIDGE_ONLY="${CAPTION_VISUAL_RESIDUAL_BRIDGE_ONLY:-false}"
VISUAL_LORA_ENABLED="${CAPTION_VISUAL_LORA_ENABLED:-false}"
VISUAL_LORA_RANK="${CAPTION_VISUAL_LORA_RANK:-16}"
VISUAL_LORA_ALPHA="${CAPTION_VISUAL_LORA_ALPHA:-32}"
VISUAL_LORA_LAYERS="${CAPTION_VISUAL_LORA_LAYERS:-null}"
VISUAL_LORA_ONLY="${CAPTION_VISUAL_LORA_ONLY:-false}"
KV_INTERFACE_DISTILL="${CAPTION_KV_INTERFACE_DISTILL:-false}"
KV_INTERFACE_TEACHER="${CAPTION_KV_INTERFACE_TEACHER:-}"
KV_INTERFACE_LAYERS="${CAPTION_KV_INTERFACE_LAYERS:-[16,20,24,28]}"
KV_INTERFACE_WEIGHT="${CAPTION_KV_INTERFACE_WEIGHT:-1.0}"
KV_INTERFACE_K_WEIGHT="${CAPTION_KV_INTERFACE_K_WEIGHT:-1.0}"
KV_INTERFACE_V_WEIGHT="${CAPTION_KV_INTERFACE_V_WEIGHT:-1.0}"
ATTENTION_ROUTING_DISTILL="${CAPTION_ATTENTION_ROUTING_DISTILL:-false}"
ATTENTION_ROUTING_TEACHER="${CAPTION_ATTENTION_ROUTING_TEACHER:-}"
ATTENTION_ROUTING_WEIGHT="${CAPTION_ATTENTION_ROUTING_WEIGHT:-1.0}"
ATTENTION_ROUTING_MAX_QUERIES="${CAPTION_ATTENTION_ROUTING_MAX_QUERIES:-64}"
ATTENTION_ROUTING_HUBER_DELTA="${CAPTION_ATTENTION_ROUTING_HUBER_DELTA:-1.0}"
ATTENTION_ROUTING_MESSAGE_WEIGHT="${CAPTION_ATTENTION_ROUTING_MESSAGE_WEIGHT:-0.0}"
ATTENTION_ROUTING_LOGIT_WEIGHT="${CAPTION_ATTENTION_ROUTING_LOGIT_WEIGHT:-0.0}"
ATTENTION_ROUTING_MESSAGE_AMPLITUDE_WEIGHT="${CAPTION_ATTENTION_ROUTING_MESSAGE_AMPLITUDE_WEIGHT:-0.25}"
ATTENTION_ROUTING_MESSAGE_HUBER_DELTA="${CAPTION_ATTENTION_ROUTING_MESSAGE_HUBER_DELTA:-1.0}"
ATTENTION_ROUTING_MESSAGE_AMPLITUDE_EPS="${CAPTION_ATTENTION_ROUTING_MESSAGE_AMPLITUDE_EPS:-1e-3}"
ATTENTION_ROUTING_MESSAGE_COSINE_EPS="${CAPTION_ATTENTION_ROUTING_MESSAGE_COSINE_EPS:-1e-6}"
CAPTION_TOKEN_DROPOUT="${CAPTION_TOKEN_DROPOUT:-false}"
CAPTION_TOKEN_DROPOUT_P_START="${CAPTION_TOKEN_DROPOUT_P_START:-0.10}"
CAPTION_TOKEN_DROPOUT_P_END="${CAPTION_TOKEN_DROPOUT_P_END:-0.30}"
SAVE_STEPS="${CAPTION_SAVE_STEPS:-}"
PLAIN_READ_TOKEN="${CAPTION_PLAIN_READ_TOKEN:-false}"
TEXT_FUSION_START_LAYER="${CAPTION_TEXT_FUSION_START_LAYER:-1}"
NUM_GPUS="${CAPTION_NUM_GPUS:-4}"
EXTRA_OVERRIDES=("$@")
export VISION_DISTILL_CHECKPOINT="${VISION_DISTILL_CHECKPOINT:-$RUN_ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c/checkpoint-12520}"

cd "$REPO"
# Some sbatch submitters export a stale Lmod shell function whose LMOD_CMD does
# not exist on Hyak compute nodes. Repair only that inherited pointer before the
# module call, then fail explicitly if the CUDA toolkit was not activated.
if [[ ! -x "${LMOD_CMD:-}" && -x /opt/ohpc/admin/lmod/lmod/libexec/lmod ]]; then
  export LMOD_CMD=/opt/ohpc/admin/lmod/lmod/libexec/lmod
  export LMOD_SETTARG_CMD=:
fi
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
: "${CUDA_HOME:?cuda/13.0.0 module did not set CUDA_HOME}"
source .venv/bin/activate
set -a
source .env
set +a

export DS_SKIP_CUDA_CHECK=1
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
mkdir -p "$RUN_ROOT" "$RUN_DIR" "$MSC_CACHE_DIR"

export WANDB_ENTITY="${WANDB_ENTITY:-leonardo666-tsinghua-university}"
export WANDB_PROJECT="${WANDB_PROJECT:-small-vlm}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-siglip2-naflex-arm-c-vlm}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-caption-sft}"
export WANDB_NAME="${WANDB_NAME:-arm-c/local-recap-1m}"
export WANDB_TAGS="${WANDB_TAGS:-vision-distill,transplant,arm-c,siglip2-naflex,caption-sft,local-wds,encoder-recap-clean-v1,1m-images}"
export WANDB_DIR="${WANDB_DIR:-$RUN_ROOT/wandb}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-siglip2-naflex-arm-c-local-recap-1m}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"
mkdir -p "$WANDB_DIR"

run_train() {
  local budget="$1"
  shift
  local -a visual_lora_args=()
  if [[ "$VISUAL_LORA_ENABLED" == true ]]; then
    # Minimal bridge experiment: only IMAGE rows receive K/V residuals. Text K/V,
    # all Q/O projections, the mask, RoPE, CE, and continued-distill path are unchanged.
    visual_lora_args+=(
      model.visual_lora.enabled=true
      model.visual_lora.rank="$VISUAL_LORA_RANK"
      model.visual_lora.alpha="$VISUAL_LORA_ALPHA"
      model.visual_lora.use_rslora=false
      model.visual_lora.condition_on_input=false
      model.visual_lora.layers="$VISUAL_LORA_LAYERS"
      'model.visual_lora.targets=[k_proj,v_proj]'
    )
  fi
  local -a kv_interface_args=(model.kv_interface_distill.enabled="$KV_INTERFACE_DISTILL")
  if [[ "$KV_INTERFACE_DISTILL" == true ]]; then
    if [[ -z "$KV_INTERFACE_TEACHER" ]]; then
      echo "CAPTION_KV_INTERFACE_TEACHER is required when K/V distillation is enabled" >&2
      return 2
    fi
    kv_interface_args+=(
      model.kv_interface_distill.teacher_checkpoint="$KV_INTERFACE_TEACHER"
      model.kv_interface_distill.layers="$KV_INTERFACE_LAYERS"
      model.kv_interface_distill.weight="$KV_INTERFACE_WEIGHT"
      model.kv_interface_distill.k_weight="$KV_INTERFACE_K_WEIGHT"
      model.kv_interface_distill.v_weight="$KV_INTERFACE_V_WEIGHT"
    )
  fi
  local -a attention_routing_args=(
    model.attention_routing_distill.enabled="$ATTENTION_ROUTING_DISTILL"
  )
  if [[ "$ATTENTION_ROUTING_DISTILL" == true ]]; then
    if [[ -z "$ATTENTION_ROUTING_TEACHER" ]]; then
      echo "CAPTION_ATTENTION_ROUTING_TEACHER is required when routing distillation is enabled" >&2
      return 2
    fi
    attention_routing_args+=(
      model.attention_routing_distill.teacher_checkpoint="$ATTENTION_ROUTING_TEACHER"
      model.attention_routing_distill.weight="$ATTENTION_ROUTING_WEIGHT"
      model.attention_routing_distill.max_queries_per_sample="$ATTENTION_ROUTING_MAX_QUERIES"
      model.attention_routing_distill.huber_delta="$ATTENTION_ROUTING_HUBER_DELTA"
      model.attention_routing_distill.message_weight="$ATTENTION_ROUTING_MESSAGE_WEIGHT"
      model.attention_routing_distill.logit_weight="$ATTENTION_ROUTING_LOGIT_WEIGHT"
      model.attention_routing_distill.message_amplitude_weight="$ATTENTION_ROUTING_MESSAGE_AMPLITUDE_WEIGHT"
      model.attention_routing_distill.message_huber_delta="$ATTENTION_ROUTING_MESSAGE_HUBER_DELTA"
      model.attention_routing_distill.message_amplitude_eps="$ATTENTION_ROUTING_MESSAGE_AMPLITUDE_EPS"
      model.attention_routing_distill.message_cosine_eps="$ATTENTION_ROUTING_MESSAGE_COSINE_EPS"
    )
  fi
  local -a save_args=()
  if [[ -n "$SAVE_STEPS" ]]; then
    save_args+=(trainer.save_steps="$SAVE_STEPS")
  fi
  python -u -m torch.distributed.run \
    --standalone \
    --nproc_per_node "$NUM_GPUS" \
    -m vlm -cn "$CONFIG_NAME" \
    dataset.batch_token_budget="$budget" \
    dataset.num_workers=8 \
    trainer.gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
    model.vision_distill_transplant.checkpoint="$VISION_DISTILL_CHECKPOINT" \
    model.vision_distill_transplant.continue_distillation="$CONTINUE_DISTILL" \
    model.vision_distill_transplant.distillation_weight="$DISTILL_WEIGHT" \
    model.vision_distill_transplant.freeze_visual_ffn="$FREEZE_VISUAL_FFN" \
    model.language_model.plain_caption_read_token="$PLAIN_READ_TOKEN" \
    model.cross_modal_mask.text_fusion_start_layer="$TEXT_FUSION_START_LAYER" \
    trainer.visual_alignment_only="$VISUAL_ALIGNMENT_ONLY" \
    trainer.visual_alignment_preserve_layers="$VISUAL_ALIGNMENT_PRESERVE_LAYERS" \
    model.visual_residual_bridge.enabled="$VISUAL_RESIDUAL_BRIDGE" \
    model.visual_residual_bridge.layer="$VISUAL_RESIDUAL_BRIDGE_LAYER" \
    trainer.visual_residual_bridge_only="$VISUAL_RESIDUAL_BRIDGE_ONLY" \
    trainer.visual_lora_only="$VISUAL_LORA_ONLY" \
    model.caption_token_dropout.enabled="$CAPTION_TOKEN_DROPOUT" \
    model.caption_token_dropout.p_start="$CAPTION_TOKEN_DROPOUT_P_START" \
    model.caption_token_dropout.p_end="$CAPTION_TOKEN_DROPOUT_P_END" \
    trainer.resume_from_checkpoint=null \
    trainer.from_pretrained="$FROM_PRETRAINED" \
    "${visual_lora_args[@]}" \
    "${kv_interface_args[@]}" \
    "${attention_routing_args[@]}" \
    "${save_args[@]}" \
    "$@"
}

echo "node=$(hostname) job=${SLURM_JOB_ID} mode=$MODE start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [[ "$MODE" == probe ]]; then
  # The user requested a large batch and an OOM-halving search. A probe uses the
  # exact model/data/optimizer path for three steps, but has no W&B run and saves
  # no checkpoint. Its isolated output dir prevents accidental auto-resume.
  export WANDB_MODE=disabled
  budget="$TOKEN_BUDGET"
  while (( budget >= 8000 )); do
    probe_dir="$RUN_ROOT/memory-probe-${SLURM_JOB_ID}-${budget}"
    memory_log="$probe_dir/gpu-memory.csv"
    mkdir -p "$probe_dir"
    echo "[probe] trying token_budget=$budget output=$probe_dir"
    (
      while true; do
        printf '%s,' "$(date +%s)"
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd, -
        sleep 2
      done
    ) >"$memory_log" &
    monitor_pid=$!
    set +e
    run_train "$budget" \
      trainer.max_steps=3 \
      trainer.report_to=none \
      trainer.save_strategy=no \
      trainer.milestone_save_steps=[] \
      trainer.output_dir="$probe_dir" \
      hydra.run.dir="$probe_dir/hydra" \
      "${EXTRA_OVERRIDES[@]}"
    status=$?
    set -e
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    if (( status == 0 )); then
      peak=$(awk -F, 'BEGIN {m=0} {for(i=2;i<=NF;i++) if($i+0>m)m=$i+0} END {print m}' "$memory_log")
      printf 'CAPTION_PROBE_SUCCESS token_budget=%d peak_memory_mib=%s\n' "$budget" "$peak" | tee "$probe_dir/result.txt"
      exit 0
    fi
    if ! rg -qi 'out of memory|CUDA error: out of memory|torch\.OutOfMemoryError' "$probe_dir" "$RUN_ROOT/slurm-${SLURM_JOB_ID}.out"; then
      echo "[probe] failed for a non-OOM reason; refusing to hide it by changing batch size" >&2
      exit "$status"
    fi
    budget=$((budget / 2))
    echo "[probe] CUDA OOM; retrying token_budget=$budget"
  done
  echo "[probe] no safe token budget at or above 8000" >&2
  exit 1
fi

if [[ "$TOKEN_BUDGET" == auto ]]; then
  if [[ -z "$PROBE_JOB_ID" ]]; then
    echo "CAPTION_TOKEN_BUDGET=auto requires CAPTION_PROBE_JOB_ID" >&2
    exit 2
  fi
  probe_result=$(find "$RUN_ROOT" -path "*/memory-probe-${PROBE_JOB_ID}-*/result.txt" -print -quit)
  if [[ -z "$probe_result" ]]; then
    echo "no successful memory-probe result found for job $PROBE_JOB_ID" >&2
    exit 2
  fi
  TOKEN_BUDGET=$(sed -n 's/.*token_budget=\([0-9][0-9]*\).*/\1/p' "$probe_result")
  if [[ -z "$TOKEN_BUDGET" ]]; then
    echo "could not parse token budget from $probe_result" >&2
    exit 2
  fi
  echo "[train] selected token_budget=$TOKEN_BUDGET from $probe_result"
fi

echo "[train] token_budget=$TOKEN_BUDGET gradient_accumulation_steps=$GRADIENT_ACCUMULATION_STEPS max_steps=$MAX_STEPS output=$RUN_DIR wandb=$WANDB_ENTITY/$WANDB_PROJECT"
echo "[train] vision_distill_checkpoint=$VISION_DISTILL_CHECKPOINT"
echo "[train] continue_distill=$CONTINUE_DISTILL distill_weight=$DISTILL_WEIGHT freeze_visual_ffn=$FREEZE_VISUAL_FFN"
echo "[train] plain_read_token=$PLAIN_READ_TOKEN text_fusion_start_layer=$TEXT_FUSION_START_LAYER"
echo "[train] visual_alignment_only=$VISUAL_ALIGNMENT_ONLY"
echo "[train] visual_alignment_preserve_layers=$VISUAL_ALIGNMENT_PRESERVE_LAYERS"
echo "[train] visual_residual_bridge=$VISUAL_RESIDUAL_BRIDGE layer=$VISUAL_RESIDUAL_BRIDGE_LAYER only=$VISUAL_RESIDUAL_BRIDGE_ONLY"
echo "[train] visual_lora=$VISUAL_LORA_ENABLED rank=$VISUAL_LORA_RANK alpha=$VISUAL_LORA_ALPHA layers=$VISUAL_LORA_LAYERS targets=k_proj,v_proj only=$VISUAL_LORA_ONLY"
echo "[train] kv_interface_distill=$KV_INTERFACE_DISTILL teacher=$KV_INTERFACE_TEACHER layers=$KV_INTERFACE_LAYERS weight=$KV_INTERFACE_WEIGHT k_weight=$KV_INTERFACE_K_WEIGHT v_weight=$KV_INTERFACE_V_WEIGHT"
echo "[train] attention_routing_distill=$ATTENTION_ROUTING_DISTILL teacher=$ATTENTION_ROUTING_TEACHER weight=$ATTENTION_ROUTING_WEIGHT max_queries=$ATTENTION_ROUTING_MAX_QUERIES huber_delta=$ATTENTION_ROUTING_HUBER_DELTA message_weight=$ATTENTION_ROUTING_MESSAGE_WEIGHT logit_weight=$ATTENTION_ROUTING_LOGIT_WEIGHT message_amplitude_weight=$ATTENTION_ROUTING_MESSAGE_AMPLITUDE_WEIGHT message_huber_delta=$ATTENTION_ROUTING_MESSAGE_HUBER_DELTA message_amplitude_eps=$ATTENTION_ROUTING_MESSAGE_AMPLITUDE_EPS message_cosine_eps=$ATTENTION_ROUTING_MESSAGE_COSINE_EPS layers=all-uniform"
echo "[train] caption_token_dropout=$CAPTION_TOKEN_DROPOUT p_start=$CAPTION_TOKEN_DROPOUT_P_START p_end=$CAPTION_TOKEN_DROPOUT_P_END"
run_train "$TOKEN_BUDGET" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.run_name="$TRAINER_RUN_NAME" \
  trainer.output_dir="$RUN_DIR" \
  hydra.run.dir="$RUN_DIR/hydra" \
  "${EXTRA_OVERRIDES[@]}"
echo "end=$(date --iso-8601=seconds)"
