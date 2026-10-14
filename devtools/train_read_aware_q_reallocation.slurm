#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=12:00:00
# Account, partition, QOS and the log path come from the sbatch line: $VLM_SBATCH_TRAIN
# from the cluster profile plus --output (docs/clusters/TEMPLATE.md).
set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT/read-aware-and-q-reallocation-20260907
ARM=${1:?read-aware|q-reallocation}
STAGE=${2:?stage1|stage2}
MODE=${3:?full|smoke|resume-smoke}
case "$ARM:$STAGE" in read-aware:stage1|read-aware:stage2|q-reallocation:stage1|q-reallocation:stage2) ;; *) exit 2;; esac
OUTPUT="$ROOT/$ARM/$STAGE"
OVERRIDES=()
if [[ "$MODE" != full ]]; then
  OUTPUT="$OUTPUT-$MODE"
  OVERRIDES+=(trainer.max_steps=3 'trainer.milestone_save_steps=[2,3]')
  if [[ "$STAGE" == stage2 ]]; then
    if [[ "$ARM" == read-aware ]]; then
      OVERRIDES+=("trainer.from_pretrained=$ROOT/$ARM/stage1-smoke/checkpoint-3")
    else
      OVERRIDES+=("model.vision_distill_transplant.checkpoint=$ROOT/$ARM/stage1-smoke/checkpoint-3")
    fi
  fi
  if [[ "$MODE" == resume-smoke ]]; then
    OVERRIDES+=("trainer.resume_from_checkpoint=$ROOT/$ARM/$STAGE-smoke/checkpoint-2")
  elif [[ "$MODE" != smoke ]]; then exit 2; fi
elif [[ "$ARM:$STAGE" == read-aware:stage2 ]]; then
  OVERRIDES+=("trainer.from_pretrained=$ROOT/$ARM/stage1/checkpoint-22667")
elif [[ "$ARM:$STAGE" == q-reallocation:stage2 ]]; then
  OVERRIDES+=("model.vision_distill_transplant.checkpoint=$ROOT/$ARM/stage1/checkpoint-12520")
fi
mkdir -p "$OUTPUT" "$ROOT/wandb"
cd "$REPO"
vlm_load_modules
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
vlm_wandb_env "$ROOT/wandb" "$ARM-$STAGE-$MODE" read-aware-and-q-reallocation-20260907
torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py \
  -cn "exp-$ARM-$STAGE" "trainer.output_dir=$OUTPUT" \
  "trainer.run_name=$WANDB_NAME" "hydra.run.dir=$OUTPUT/hydra" "${OVERRIDES[@]}"
