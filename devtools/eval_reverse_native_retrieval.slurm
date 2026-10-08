#!/usr/bin/env bash
#SBATCH --job-name=rev-native-ret
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-reverse-manifold-alternating-20260826/logs/retrieval-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-reverse-manifold-alternating-20260826/logs/retrieval-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
BENCHMARK=/gpfs/scrubbed/jiawei/benchmarks/CAPEval
CHECKPOINT=${CHECKPOINT:?set CHECKPOINT}
TEACHER_CHECKPOINT=${TEACHER_CHECKPOINT:?set TEACHER_CHECKPOINT}
OUTPUT=${OUTPUT:?set OUTPUT}

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
mkdir -p "$(dirname "$OUTPUT")"

echo "node=$(hostname) job=$SLURM_JOB_ID checkpoint=$CHECKPOINT start=$(date --iso-8601=seconds)"
python -u devtools/eval_reverse_native_retrieval.py \
  --checkpoint "$CHECKPOINT" \
  --teacher-checkpoint "$TEACHER_CHECKPOINT" \
  --images-dir "$BENCHMARK/data/image" \
  --captions-jsonl "$BENCHMARK/data/gt_caption.jsonl" \
  --output "$OUTPUT" \
  --batch-size 4 \
  --bootstrap-samples 20000 \
  --seed 0
echo "end=$(date --iso-8601=seconds)"
