#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-structure-20260905/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-structure-20260905/logs/%x-%j.log

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-structure-20260905
ARM=${1:?usage: sbatch $0 blocks|preparation|dropout|cappa|control MODE}
MODE=${2:?modes: smoke|resume-smoke|pilot|full-smoke|full-resume-smoke|full|benchmark}
BLOCKS=0.0
PREPARATION=false
DROPOUT=false
CAPPA=0.0
CAPPA_FULL=false
case "$ARM" in
  blocks) BLOCKS=0.5 ;;
  preparation) PREPARATION=true ;;
  dropout) DROPOUT=true ;;
  cappa) CAPPA=0.75; CAPPA_FULL=true ;;
  source-separated|read-token-control|content-read|shared-visual-o|image-q64|image-temperature) ;;
  control) ;;
  *) exit 2 ;;
esac
OUTPUT="$ROOT/$ARM/$MODE"
OVERRIDES=()
CONFIG=exp-native-caption-structure-pilot
case "$MODE" in
  full) CONFIG=exp-native-caption-structure-full ;; # submit with --time=12:00:00
  full-smoke)
    CONFIG=exp-native-caption-structure-full
    OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[2,3]')
    ;;
  full-resume-smoke)
    CONFIG=exp-native-caption-structure-full
    OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[2,3]'
      "trainer.resume_from_checkpoint=$ROOT/$ARM/full-smoke/checkpoint-2")
    ;;
  smoke) OVERRIDES+=(trainer.max_steps=3) ;;
  resume-smoke)
    OVERRIDES+=(trainer.max_steps=3 "trainer.resume_from_checkpoint=$ROOT/$ARM/smoke/checkpoint-2")
    ;;
  pilot|benchmark) ;;
  *) exit 2 ;;
esac
if [[ "$ARM" == cappa || "$ARM" == source-separated || "$ARM" == read-token-control || "$ARM" == content-read || "$ARM" == shared-visual-o || "$ARM" == image-q64 || "$ARM" == image-temperature ]]; then
  OVERRIDES+=(model.language_model.plain_caption_read_token=true)
fi
if [[ "$ARM" == source-separated || "$ARM" == content-read || "$ARM" == shared-visual-o || "$ARM" == image-q64 || "$ARM" == image-temperature ]]; then
  OVERRIDES+=(model.source_routed_attention.conditional_separate_sources=true)
fi
if [[ "$ARM" == image-q64 ]]; then
  OVERRIDES+=(model.source_routed_attention.conditional_image_q_rank=64)
fi
if [[ "$ARM" == image-temperature ]]; then
  OVERRIDES+=(model.source_routed_attention.conditional_image_temperature=true)
fi
if [[ "$ARM" == content-read ]]; then
  OVERRIDES+=(model.source_routed_attention.conditional_content_only_image_read=true)
fi
if [[ "$ARM" == shared-visual-o ]]; then
  OVERRIDES+=(model.source_routed_attention.conditional_reuse_visual_o=true)
fi
mkdir -p "$ROOT/logs" "$OUTPUT" "$ROOT/wandb"
cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_MODE=offline WANDB_DIR="$ROOT/wandb"
export WANDB_PROJECT=small-vlm WANDB_RUN_GROUP=caption-structure-20260905
if [[ "$MODE" == benchmark ]]; then
  # Submit with --gpus=h200:1 --cpus-per-task=8 --mem=120G.
  if [[ "$ARM" == source-separated || "$ARM" == content-read || "$ARM" == shared-visual-o || "$ARM" == image-q64 || "$ARM" == image-temperature ]]; then
    REFERENCE=read-token-control
    if [[ "$ARM" != source-separated ]]; then REFERENCE=source-separated; fi
    exec .venv/bin/python devtools/benchmark_native_reader_inference.py \
      --model "$ARM=$ROOT/$ARM/full-smoke/checkpoint-3" \
      --model "$REFERENCE=$ROOT/$REFERENCE/full-smoke/checkpoint-3" \
      --image /gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg \
      --output "$ROOT/$ARM/smoke-inference-benchmark.json" \
      --max-new-tokens 64 --warmup-runs 2 --measured-runs 5
  fi
  exec .venv/bin/python devtools/benchmark_native_reader_inference.py \
    --model "control=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-final-token-kd-20260905/control/pilot/checkpoint-1000" \
    --model "blocks=$ROOT/blocks/smoke/checkpoint-3" \
    --model "preparation=$ROOT/preparation/smoke/checkpoint-3" \
    --image /gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg \
    --output "$ROOT/smoke-inference-benchmark.json" \
    --max-new-tokens 64 --warmup-runs 2 --measured-runs 5
fi
echo "arm=$ARM mode=$MODE blocks=$BLOCKS preparation=$PREPARATION dropout=$DROPOUT cappa=$CAPPA full_attention=$CAPPA_FULL objective=CE+final-retention output=$OUTPUT"
.venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" \
  "model.caption_block_fraction=$BLOCKS" "model.shared_image_preparation=$PREPARATION" \
  "model.caption_token_dropout.enabled=$DROPOUT" \
  "model.cappa.parallel_fraction=$CAPPA" "model.cappa.full_attention=$CAPPA_FULL" \
  model.caption_token_dropout.p_start=0.10 model.caption_token_dropout.p_end=0.30 \
  "trainer.output_dir=$OUTPUT" "trainer.run_name=caption-structure-$ARM-$MODE" \
  "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}"
