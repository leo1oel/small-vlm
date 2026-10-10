#!/usr/bin/env bash
#SBATCH --job-name=tf-bypass-audit
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-native-arm-e-causal-audit-20260903/teacher-forcing-bypass/slurm-%j.out

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
OUT=$ROOT/caption-native-arm-e-causal-audit-20260903/teacher-forcing-bypass
EVAL=/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set

cd "$REPO"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export PYTHONPATH="$REPO/src:$REPO/devtools"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
echo "node=$(hostname) job=$SLURM_JOB_ID start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -u devtools/caption_teacher_forcing_bypass_audit.py \
  --model strict-native=$ROOT/caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full/checkpoint-22667 \
  --model external-arm-e=$ROOT/caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667 \
  --eval-set-dir "$EVAL" \
  --target-manifest "$REPO/artifacts/caption-audits/functionality12-manual-regions.json" \
  --output "$OUT/results.json"
echo "end=$(date --iso-8601=seconds)"
