#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/text-kv-reader-20260907/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/text-kv-reader-20260907/logs/%x-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=${ROOT:-/gpfs/scrubbed/jiawei/vision-distill-stage1/text-kv-reader-20260907}
CONFIG=${CONFIG:-exp-native-text-kv-reader-full}
LABEL=${LABEL:-text-kv-reader}
MODE=${1:?full|smoke|resume-smoke|benchmark}
OUTPUT="$ROOT/$MODE"
OVERRIDES=()
case "$MODE" in
  full|benchmark) ;;
  smoke) OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[2,3]') ;;
  resume-smoke) OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[2,3]' "trainer.resume_from_checkpoint=$ROOT/smoke/checkpoint-2") ;;
  *) exit 2 ;;
esac
mkdir -p "$OUTPUT" "$ROOT/wandb"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export PYTHONPATH="$REPO/src" HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_MODE=offline WANDB_DIR="$ROOT/wandb" WANDB_PROJECT=small-vlm
if [[ "$MODE" == benchmark ]]; then
  exec .venv/bin/python devtools/benchmark_native_reader_inference.py \
    --model "$LABEL=$ROOT/smoke/checkpoint-3" \
    --model "source-separated=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-structure-20260905/source-separated/full-smoke/checkpoint-3" \
    --image /gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg \
    --output "$ROOT/inference-benchmark.json" --max-new-tokens 64 --warmup-runs 2 --measured-runs 5
fi
.venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "$CONFIG" "trainer.output_dir=$OUTPUT" \
  "trainer.run_name=$LABEL-$MODE" "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}" "${@:2}"
