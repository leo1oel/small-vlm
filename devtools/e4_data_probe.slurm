#!/usr/bin/env bash
#SBATCH --job-name=e4-data-probe
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/e4-data-probe-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/e4-data-probe-%j.log

set -euo pipefail
: "${RUN_DIR:?set RUN_DIR}"
: "${PROBE:?set PROBE=imagenet, ade20k, or coco}"
export WANDB_MODE=offline
case "$PROBE" in
  imagenet) REPRESENTATIONS="native_hidden student_projected" RUN_DIR="$RUN_DIR" PROBE=imagenet exec bash devtools/vision_distill_final_probe.slurm ;;
  ade20k) RUN_DIR="$RUN_DIR" PROBE=ade20k exec bash devtools/vision_distill_final_probe.slurm ;;
  coco) CHECKPOINT="$RUN_DIR/checkpoint-12520" OUT="$RUN_DIR/eval/coco-karpathy-retrieval-attentive" REPRESENTATION=student_projected exec bash devtools/coco_karpathy_retrieval_probe.slurm ;;
  *) echo "invalid PROBE=$PROBE" >&2; exit 2 ;;
esac
