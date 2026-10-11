#!/usr/bin/env bash
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
source "$REPO/devtools/cluster_env.sh"
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/conditional-kv-interface-20260914
MODE=${1:?smoke resume-smoke full}
OVERRIDES=()
case "$MODE" in
  smoke) OVERRIDES+=(trainer.max_steps=3 trainer.save_steps=2 'trainer.milestone_save_steps=[2,3]') ;;
  resume-smoke) OVERRIDES+=(trainer.max_steps=3 trainer.save_steps=2 'trainer.milestone_save_steps=[2,3]' "trainer.resume_from_checkpoint=$ROOT/smoke/checkpoint-2") ;;
  full) ;;
  *) exit 2 ;;
esac
type module &>/dev/null || source /opt/ohpc/admin/lmod/lmod/init/bash
vlm_load_modules
export PYTHONPATH="$REPO/src" PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$VLM_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_MODE=offline WANDB_DIR="$ROOT/wandb"
export TMPDIR="/tmp/kvi-${SLURM_JOB_ID}" MSC_CACHE_DIR=/gpfs/scrubbed/jiawei/msc-cache
OUTPUT="$ROOT/$MODE"
mkdir -p "$OUTPUT" "$TMPDIR" "$WANDB_DIR"
exec "$REPO/.venv/bin/torchrun" --standalone --nproc_per_node=4 "$REPO/devtools/run_vlm_with_sdpa_backend.py" \
  -cn exp-native-conditional-kv-interface-caption-full \
  "trainer.output_dir=$OUTPUT" "trainer.run_name=conditional-kv-interface-$MODE-20260914" \
  "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}"
