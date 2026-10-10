#!/usr/bin/env bash
#SBATCH --job-name=precision-eval
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/logs/eval-%j.out
set -euo pipefail
CHECKPOINT=${1:?checkpoint path}
OUTPUT_DIR=${2:?evaluation output directory}
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
cd "$REPO"
# VLM_VENV selects the library env; the default is the torch 2.14.1 + transformers 5.19.0
# env built from uv.lock. Set VLM_VENV=/gpfs/scrubbed/jiawei/venvs/small-vlm-orb for the
# previous torch 2.12.0 + transformers 5.10.1 env, e.g. to extend a campaign begun on it.
VLM_VENV=${VLM_VENV:-/gpfs/scrubbed/jiawei/venvs/small-vlm-t214}
source "$VLM_VENV/bin/activate"
export PYTHONPATH="$REPO/src:$REPO/devtools" HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUTPUT_DIR"
# Hash every *config.json: native checkpoints carry preprocessor_config.json but
# external-encoder checkpoints only processor_config.json.
sha256sum "$CHECKPOINT"/*.safetensors "$CHECKPOINT"/*config.json > "$OUTPUT_DIR/checkpoint-sha256.txt"
uv pip freeze --python "$(which python)" > "$OUTPUT_DIR/env-freeze-${SLURM_JOB_ID}.txt"
{ echo "venv=$(cd "$VLM_VENV" && pwd -P) commit=$(git rev-parse HEAD)"
  # cudnn.version() raises when LD_LIBRARY_PATH shadows the bundled cuDNN with an older one.
  python -c 'import torch
try: cudnn = torch.backends.cudnn.version()
except RuntimeError as error: cudnn = f"unloadable: {error}"
print(torch.__version__, torch.version.cuda, cudnn, torch.cuda.nccl.version())'
} > "$OUTPUT_DIR/env-torch-${SLURM_JOB_ID}.txt"
python -u devtools/paper_heldout_score.py "$CHECKPOINT" \
  artifacts/paper-heldout-20261002-coco-val1000 "$OUTPUT_DIR/coco1000.json" \
  --allow-unverified-overlap
# All four captions use the same math backend and the original full-caption
# protocol, not first-paragraph truncation or a different prompt.
python -u -c 'import runpy, torch
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    runpy.run_path("devtools/eval_capeval_caption.py", run_name="__main__")' \
  --checkpoint "$CHECKPOINT" \
  --images-dir /gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image \
  --checklist-jsonl /gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/checklist.jsonl \
  --output "$OUTPUT_DIR/capeval-captions.json" --max-new-tokens 1024
