#!/usr/bin/env bash
#SBATCH --job-name=paper-readable-stage1
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=20:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/paper-readable-stage1-20261002/logs/%j.out
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/paper-readable-stage1-20261002
MODE=${1:?smoke or full}
NPROC=${NPROC:-4}
case "$MODE" in
  smoke) STEPS=3; SAVE=3; MILESTONES='[3]' ;;
  full) STEPS=20000; SAVE=1000; MILESTONES='[1000,5000,10000,15000,20000]' ;;
  *) exit 2 ;;
esac
if [[ "$MODE" == full && "$NPROC" != 4 ]]; then exit 2; fi
OUT="$ROOT/$MODE"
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
torchrun --standalone --nproc_per_node="$NPROC" devtools/paper_reader_train.py \
  -cn exp-paper-readable-stage1 trainer.output_dir="$OUT" trainer.run_name="paper-readable-$MODE" \
  trainer.max_steps="$STEPS" trainer.save_steps="$SAVE" "trainer.milestone_save_steps=$MILESTONES" \
  trainer.save_total_limit=3 hydra.run.dir="$OUT/hydra"
