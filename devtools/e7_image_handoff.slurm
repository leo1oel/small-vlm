#!/usr/bin/env bash
#SBATCH --job-name=e7-handoff
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --array=0-5%1
#SBATCH --output=/gpfs/scrubbed/jiawei/encoder-free-study/e7/logs/%A-%a.out

set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
STUDY=/gpfs/scrubbed/jiawei/encoder-free-study
tags=(llava15_7 qwen25vl_7 sail neo10_2 mono eve2 neo10_9 neo15_2 neo15_9 gemma12 fuyu)
tag=${tags[$SLURM_ARRAY_TASK_ID]}
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source "$STUDY/env-neo/bin/activate"
export HF_HOME="$STUDY/hf"
case "$tag" in
  qwen25vl_7|sail|neo10_9) export HF_HOME="$STUDY/hf-v2" ;;
  eve2|neo15_2|neo15_9) export HF_HOME="$STUDY/hf-v3" ;;
  gemma12) source "$STUDY/env/bin/activate"; export HF_HOME="$STUDY/hf-v2" ;;
  fuyu) source "$STUDY/env/bin/activate"; export HF_HOME="$STUDY/hf-v3" ;;
esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
mkdir -p "$STUDY/e7/logs" "$STUDY/e7/results"
cd "$REPO"
extra=()
[[ -n "${LIMIT:-}" ]] && extra=(--limit "$LIMIT")
[[ "${SKIP_PROBES:-0}" == 1 ]] && extra+=(--skip-probes)
OUTPUT_ROOT=${OUTPUT_ROOT:-$STUDY/e7/results}
mkdir -p "$OUTPUT_ROOT"
python devtools/e7_image_handoff.py "$tag" --output "$OUTPUT_ROOT/$tag${LIMIT:+-smoke}.json" "${extra[@]}"
