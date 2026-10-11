#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=14:00:00
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/internal-query-20260919
ARM=${1:?text-o or reader-o}
MODE=${2:?smoke or full}
case "$ARM" in
  text-o) REUSE=true ;;
  reader-o) REUSE=false ;;
  *) exit 2 ;;
esac
OVERRIDES=()
case "$MODE" in
  smoke) OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[3]' trainer.save_steps=3) ;;
  full) ;;
  *) exit 2 ;;
esac
OUTPUT="$ROOT/$ARM/$MODE"
mkdir -p "$OUTPUT" "$ROOT/wandb"
cd "$REPO"
type module &>/dev/null || source /etc/profile.d/lmod.sh
vlm_load_modules
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline WANDB_DIR="$ROOT/wandb" WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=internal-query-20260919
.venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn exp-native-internal-query-full \
  "model.source_routed_attention.conditional_reuse_text_o=$REUSE" \
  "trainer.output_dir=$OUTPUT" "trainer.run_name=internal-query-$ARM-$MODE" \
  "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}"
