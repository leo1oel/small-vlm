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
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-final-token-kd-20260905/logs/%x-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-final-token-kd-20260905/logs/%x-%j.log

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-final-token-kd-20260905
ARM=${1:?usage: sbatch $0 kd|control smoke|pilot|resume-smoke}
MODE=${2:?usage: sbatch $0 kd|control smoke|pilot|resume-smoke}
case "$ARM" in
  kd) ENABLED=true ;;
  control) ENABLED=false ;;
  *) exit 2 ;;
esac
OUTPUT="$ROOT/$ARM/$MODE"
OVERRIDES=()
case "$MODE" in
  smoke) OVERRIDES+=(trainer.max_steps=3) ;;
  resume-smoke)
    OVERRIDES+=(trainer.max_steps=3 "trainer.resume_from_checkpoint=$ROOT/$ARM/smoke/checkpoint-2")
    ;;
  pilot) ;;
  *) exit 2 ;;
esac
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
export WANDB_PROJECT=small-vlm WANDB_RUN_GROUP=final-token-kd-20260905
echo "arm=$ARM mode=$MODE objective=CE+retention KL=$ENABLED output=$OUTPUT"
.venv/bin/torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn exp-native-conditional-final-token-kd-pilot \
  "model.final_token_distill.enabled=$ENABLED" \
  "trainer.output_dir=$OUTPUT" "trainer.run_name=final-token-$ARM-$MODE" \
  "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}"
