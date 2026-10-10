#!/usr/bin/env bash
#SBATCH --job-name=pure-r512-cap
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=16:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-pure-visual-rslora-r512-only-20260904/logs/train-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-pure-visual-rslora-r512-only-20260904/logs/train-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-pure-visual-rslora-r512-only-20260904
SOURCE=/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-pure-lora-r512/checkpoint-12520
CONFIG=exp-native-qwen3-siglip2-naflex-arm-lora-r512-only-continued-distill-caption-full
MODE=${1:-}

case "$MODE" in
  smoke|smoke-fixed)
    OUTPUT="$ROOT/$MODE"
    MAX_STEPS=3
    SAVE_STEPS=3
    MILESTONES='[3]'
    ;;
  full|full-fixed)
    OUTPUT="$ROOT/$MODE"
    MAX_STEPS=22667
    SAVE_STEPS=1000
    MILESTONES='[100,500,1000,5000,10000,15000,20000,22667]'
    ;;
  *)
    echo "usage: sbatch $0 {smoke|smoke-fixed|full|full-fixed}" >&2
    exit 2
    ;;
esac

for artifact in model.safetensors vision_distill_config.json trainer_state.json; do
  if [[ ! -s "$SOURCE/$artifact" ]]; then
    echo "incomplete Stage-1 source: $SOURCE/$artifact" >&2
    exit 1
  fi
done

SOURCE_MANIFEST="$SOURCE/vision_distill_config.json"
jq -e '
  .schema == 3 and
  .arm == "LORA" and
  .adapter_state_dict_schema == "routed_lora_v1" and
  .visual_lora.rank == 512 and
  .visual_lora.alpha == 8 and
  .visual_lora.use_rslora == true and
  .visual_lora.base_weights_frozen == true and
  .visual_lora.routing == "tokenwise_visual_mask" and
  .visual_lora.targets == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
' "$SOURCE_MANIFEST" >/dev/null

mkdir -p "$ROOT/logs" "$OUTPUT"
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate

export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1
export VLM_CHECKPOINT_CHUNKED_CE=1

echo "Pure visual rsLoRA-r512-only strict-native caption run"
echo "mode=$MODE source=$SOURCE output=$OUTPUT max_steps=$MAX_STEPS"
echo "trainable: 196 image-routed LoRA adapters (322,961,408 A/B parameters)"
echo "frozen: patch connector, Qwen base matrices/norms/embeddings/lm_head"
echo "objectives: caption CE + final-layer frozen Stage-1 retention"

torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  trainer.output_dir="$OUTPUT" \
  trainer.run_name="native-pure-visual-rslora-r512-only-$MODE-20260904" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.save_steps="$SAVE_STEPS" \
  "trainer.milestone_save_steps=$MILESTONES" \
  hydra.run.dir="$OUTPUT/hydra"

LOG="$OUTPUT/hydra/vlm.log"
rg -q '\[visual-lora-only\].*adapters=196 trainable=323.0M' "$LOG"
rg -q 'model: decay params: 322,961,408, no_decay params: 0 \(trainable\)' "$LOG"
