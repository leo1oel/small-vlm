#!/usr/bin/env bash
#SBATCH --job-name=precision-control
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/logs/%j.out
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
# The campaign root is required: precision-controls-20261006 holds the four
# finished runs, so a fixed default would resume them instead of starting afresh.
ROOT=${PRECISION_CONTROL_ROOT:?set PRECISION_CONTROL_ROOT to a new campaign directory}
ARM=${1:?control or conditional}
PRECISION=${2:?fp32 or bf16_legacy}
MODE=${3:?smoke, resume-check or full}
case "$ARM" in
  control) CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full ;;
  conditional) CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-caption-full ;;
  *) exit 2 ;;
esac
case "$PRECISION" in fp32|bf16_legacy) ;; *) exit 2 ;; esac
# Smoke retains the full schedule horizon and stops after four updates. Its
# artifacts are separate from full training. Every mode refuses a directory that
# already holds checkpoints unless RESUME=1 (resume-check's second invocation).
case "$MODE" in
  smoke|resume-check) export VLM_SEGMENT_STEPS=4; MILESTONES='[0]'; SAVE=1000 ;;
  full) MILESTONES='[0,1000,5000,10000,20000,22667]'; SAVE=1000 ;;
  *) exit 2 ;;
esac
OUT="$ROOT/$ARM/$PRECISION/$MODE"
MAX_STEPS=22667
cd "$REPO"
source devtools/run_dir_guard.sh
guard_run_dir "$OUT" "$MAX_STEPS"
mkdir -p "$OUT" "$ROOT/logs"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
# VLM_VENV selects the library env; the default is the torch 2.14.1 + transformers 5.19.0
# env built from uv.lock. Set VLM_VENV=/gpfs/scrubbed/jiawei/venvs/small-vlm-orb for the
# previous torch 2.12.0 + transformers 5.10.1 env, e.g. to extend a campaign begun on it.
VLM_VENV=${VLM_VENV:-/gpfs/scrubbed/jiawei/venvs/small-vlm-t214}
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLM_DISABLE_CUDNN_SDPA=1 VLM_CHECKPOINT_CHUNKED_CE=1
export WANDB_MODE=offline WANDB_DIR="$OUT" WANDB_PROJECT=small-vlm
sha256sum src/vlm/models/modeling_vlm.py src/vlm/models/image_processing_raw.py \
  src/vlm/train/train.py src/vlm/train/optimizer.py src/vlm/train/vlm_trainer.py \
  devtools/train_precision_control.py > "$OUT/source-sha256-${SLURM_JOB_ID}.txt"
uv pip freeze --python "$(which python)" > "$OUT/env-freeze-${SLURM_JOB_ID}.txt"
{ echo "venv=$(cd "$VLM_VENV" && pwd -P) commit=$(git rev-parse HEAD)"
  # cudnn.version() raises when LD_LIBRARY_PATH shadows the bundled cuDNN with an older one.
  python -c 'import torch
try: cudnn = torch.backends.cudnn.version()
except RuntimeError as error: cudnn = f"unloadable: {error}"
print(torch.__version__, torch.version.cuda, cudnn, torch.cuda.nccl.version())'
} > "$OUT/env-torch-${SLURM_JOB_ID}.txt"
torchrun --standalone --nproc_per_node=4 devtools/train_precision_control.py \
  --parameter-storage "$PRECISION" -cn "$CONFIG" \
  trainer.output_dir="$OUT" trainer.run_name="precision-$ARM-$PRECISION-$MODE" \
  trainer.max_steps="$MAX_STEPS" trainer.save_steps="$SAVE" "trainer.milestone_save_steps=$MILESTONES" \
  trainer.save_total_limit=3 hydra.run.dir="$OUT/hydra"
