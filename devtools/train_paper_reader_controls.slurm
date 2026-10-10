#!/usr/bin/env bash
#SBATCH --job-name=paper-reader
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/paper-reader-controls-20261002/logs/%j.out
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/paper-reader-controls-20261002
ARM=${1:?arm} MODE=${2:?smoke or full}
CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
overrides=(model.separate_image_reader.enabled=true
  model.separate_image_reader.reuse_native_kv=true
  model.separate_image_reader.reuse_native_o=true
  model.separate_image_reader.gain_parameterization=log
  model.separate_image_reader.gain_init=1.0)
case "$ARM" in
  log-slow) ;;
  log-fast) overrides+=(model.separate_image_reader.reader_lr_multiplier=100) ;;
  log-fast-visual10) overrides+=(model.separate_image_reader.reader_lr_multiplier=100 model.separate_image_reader.visual_lr_multiplier=10) ;;
  linear-fast) overrides+=(model.separate_image_reader.gain_parameterization=linear model.separate_image_reader.gain_init=0.0 model.separate_image_reader.reader_lr_multiplier=100) ;;
  o-copy-slow|o-copy-fast-visual10)
    overrides+=(model.separate_image_reader.reuse_native_o=false model.separate_image_reader.gain_parameterization=linear model.separate_image_reader.o_init=text_copy)
    [[ "$ARM" == o-copy-slow ]] || overrides+=(model.separate_image_reader.reader_lr_multiplier=100 model.separate_image_reader.visual_lr_multiplier=10)
    ;;
  kv-copy-fast-visual10)
    overrides+=(model.separate_image_reader.reuse_native_kv=false model.separate_image_reader.reader_lr_multiplier=100 model.separate_image_reader.visual_lr_multiplier=10)
    ;;
  bias-fast-visual10)
    overrides=(model.source_routed_attention.mode=image_bias model.source_routed_attention.image_bias_lr_multiplier=100 model.separate_image_reader.visual_lr_multiplier=10)
    ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
case "$MODE" in
  smoke) STEPS=3; SAVE=3; MILESTONES='[3]' ;;
  full) STEPS=22667; SAVE=1000; MILESTONES='[100,500,1000,5000,10000,15000,20000,22667]' ;;
  *) exit 2 ;;
esac
OUT="$ROOT/$ARM/$MODE"
mkdir -p "$OUT" "$ROOT/logs"
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_MODE=offline WANDB_DIR="$OUT" WANDB_PROJECT=small-vlm
sha256sum src/vlm/models/modeling_vlm.py src/vlm/vlm.py src/vlm/train/optimizer.py devtools/paper_reader_train.py > "$OUT/source-sha256.txt"
printf '%s\n' "${overrides[@]}" > "$OUT/overrides.txt"
torchrun --standalone --nproc_per_node=4 devtools/paper_reader_train.py -cn "$CONFIG" \
  "${overrides[@]}" trainer.output_dir="$OUT" trainer.run_name="paper-$ARM-$MODE" \
  trainer.max_steps="$STEPS" trainer.save_steps="$SAVE" "trainer.milestone_save_steps=$MILESTONES" \
  trainer.save_total_limit=3 hydra.run.dir="$OUT/hydra"
