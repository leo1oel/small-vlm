#!/usr/bin/env bash
#SBATCH --job-name=mmvp-fusion-full
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --array=0-8%3
#SBATCH --output=/gpfs/scrubbed/jiawei/encoder-free-study/mmvp-fusion-window/logs/full-%A-%a.out
#SBATCH --error=/gpfs/scrubbed/jiawei/encoder-free-study/mmvp-fusion-window/logs/full-%A-%a.out

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
STUDY=/gpfs/scrubbed/jiawei/encoder-free-study
ROOT=$STUDY/mmvp-fusion-window
TAGS=(neo10_2 neo10_9 neo15_2 neo15_9 sail gemma12 mono eve2 fuyu llava15_7 qwen25vl_7)
tag=${TAGS[$SLURM_ARRAY_TASK_ID]}

type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
case "$tag" in
  neo10_2|mono|llava15_7)
    source "$STUDY/env-neo/bin/activate"
    export HF_HOME="$STUDY/hf"
    ;;
  neo10_9|sail|qwen25vl_7)
    source "$STUDY/env-neo/bin/activate"
    export HF_HOME="$STUDY/hf-v2"
    ;;
  gemma12)
    source "$STUDY/env/bin/activate"
    export HF_HOME="$STUDY/hf-v2"
    ;;
  neo15_2|neo15_9|eve2)
    source "$STUDY/env-neo/bin/activate"
    export HF_HOME="$STUDY/hf-v3"
    ;;
  fuyu)
    source "$STUDY/env/bin/activate"
    export HF_HOME="$STUDY/hf-v3"
    ;;
esac
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$STUDY/cache/triton"
export XDG_CACHE_HOME="$STUDY/cache/xdg"

cd "$REPO"
mkdir -p "$ROOT/logs" "$ROOT/full"
(
  flock 9
  HF_HOME=/gpfs/scrubbed/jiawei/hf HF_HUB_OFFLINE=1 \
    "$REPO/.venv/bin/python" devtools/materialize_mmvp.py "$ROOT/dataset"
) 9>"$ROOT/dataset.lock"
OUTPUT_ROOT=${OUTPUT_ROOT:-$ROOT/full}
if [[ "$(jq -r '.status // ""' "$OUTPUT_ROOT/$tag/metadata.json" 2>/dev/null || true)" == complete ]]; then
  echo "existing complete result: $OUTPUT_ROOT/$tag"
  exit 0
fi
echo "host=$(hostname) tag=$tag job=$SLURM_JOB_ID start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
extra=()
[[ -n "${LIMIT_PAIRS:-}" ]] && extra+=(--limit-pairs "$LIMIT_PAIRS")
python devtools/mmvp_native_fusion_window.py "$tag" \
  --output-dir "$OUTPUT_ROOT" \
  --dataset-dir "$ROOT/dataset" \
  --depths "${DEPTHS:-all}" \
  --bootstrap-samples 2000 "${extra[@]}"
echo "end=$(date --iso-8601=seconds)"
