#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=20:00:00
# Account, partition, QOS and the log path come from the sbatch line: $VLM_SBATCH_TRAIN
# from the cluster profile plus --output (docs/clusters/TEMPLATE.md).
set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/joint-read-aware-20260907
STAGE=${1:?stage1|stage2}
MODE=${2:?full|smoke|resume-smoke}
case "$STAGE" in stage1|stage2) ;; *) exit 2;; esac
OUTPUT="$ROOT/$STAGE"
OVERRIDES=()
if [[ "$MODE" != full ]]; then
  OUTPUT="$OUTPUT-$MODE"
  OVERRIDES+=(trainer.max_steps=6 'trainer.milestone_save_steps=[2,6]')
  if [[ "$STAGE" == stage2 ]]; then
    OVERRIDES+=("trainer.from_pretrained=$ROOT/stage1-smoke/checkpoint-6")
  fi
  if [[ "$MODE" == resume-smoke ]]; then
    OVERRIDES+=("trainer.resume_from_checkpoint=$ROOT/$STAGE-smoke/checkpoint-2")
  elif [[ "$MODE" != smoke ]]; then exit 2; fi
elif [[ "$STAGE" == stage2 ]]; then
  OVERRIDES+=("trainer.from_pretrained=$ROOT/stage1/checkpoint-20000")
fi
mkdir -p "$OUTPUT" "$ROOT/wandb"
cd "$REPO"
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
vlm_wandb_env "$ROOT/wandb" "joint-read-aware-$STAGE-$MODE" joint-read-aware-20260907
torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "exp-joint-read-aware-$STAGE" "trainer.output_dir=$OUTPUT" \
  "trainer.run_name=$WANDB_NAME" "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}" "${@:3}"
