#!/usr/bin/env bash
#SBATCH --job-name=attentive-probe
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=08:00:00
# One-epoch ImageNet-1k attentive probe of a caption checkpoint's image rows after every
# language-model layer (devtools/imagenet_vision_distill_probe.py --all-lm-image-layers),
# the tier-A measurement for final checkpoints; milestones use the 100-class centroid
# probe of eval_tier_a.slurm instead. Runs on the training shape, one rank per GPU:
#   devtools/submit.sh train devtools/eval_imagenet_attentive_probe.slurm <checkpoint> <output dir>
# writes <output dir>/results.json (per-layer top-1). SMOKE=1 trains and validates on a few
# batches, so it fits one small GPU (submit with --gpus=1 and a short QoS).
set -euo pipefail
CHECKPOINT=${1:?checkpoint directory (.../checkpoint-<step>)}
OUTPUT_DIR=${2:?output dir}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
CHECKPOINT=$(cd "$CHECKPOINT" && pwd)
STEP=${CHECKPOINT##*/checkpoint-}
[[ "$STEP" =~ ^[0-9]+$ ]] || { echo "expected a .../checkpoint-<step> directory: $CHECKPOINT" >&2; exit 2; }
# One rank per visible device (nvidia-smi -L also lists a MIG slice's parent GPU).
NPROC=$(python -c "import torch; print(torch.cuda.device_count())")
CPUS=${SLURM_CPUS_PER_TASK:-1}
WORKERS=$((CPUS / NPROC > 8 ? 8 : CPUS / NPROC))
export OMP_NUM_THREADS=1
mkdir -p "$OUTPUT_DIR"
source devtools/launcher_provenance.sh
write_provenance "$OUTPUT_DIR"
# The settings of the Stage-1 probes (vision_distill_final_probe.slurm): 128 images per
# rank, 8 accumulation steps, AdamW 1e-3, one epoch; 32 per rank and 2 steps on 1 GPU.
BATCH=128 ACCUM=8 LIMITS=()
[[ "$NPROC" -ge 4 ]] || { BATCH=32; ACCUM=2; }
[[ -z "${SMOKE:-}" ]] || LIMITS=(--epoch-length 8 --val-length 8)
torchrun --standalone --nproc_per_node="$NPROC" devtools/imagenet_vision_distill_probe.py \
  "$(dirname "$CHECKPOINT")" --step "$STEP" --all-lm-image-layers \
  --imagenet-root "$VLM_IMAGENET" --output-dir "$OUTPUT_DIR" \
  --epochs 1 --batch-size "$BATCH" --val-batch-size "$BATCH" \
  --gradient-accumulation-steps "$ACCUM" --lr 1e-3 --weight-decay 0.01 \
  --workers "$WORKERS" --seed 0 "${LIMITS[@]}"
echo "[attentive-probe] result=$OUTPUT_DIR/results.json"
