#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=02:00:00
# Account, partition, QOS and the log path come from the sbatch line: $VLM_SBATCH_TRAIN
# from the cluster profile plus --output (docs/clusters/TEMPLATE.md).

set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/caption-final-token-kd-20260905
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
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
vlm_wandb_env "$ROOT/wandb" "final-token-$ARM-$MODE" final-token-kd-20260905
echo "arm=$ARM mode=$MODE objective=CE+retention KL=$ENABLED output=$OUTPUT"
torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn exp-native-conditional-final-token-kd-pilot \
  "model.final_token_distill.enabled=$ENABLED" \
  "trainer.output_dir=$OUTPUT" "trainer.run_name=$WANDB_NAME" \
  "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}"
