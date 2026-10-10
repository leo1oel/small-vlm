#!/usr/bin/env bash
#SBATCH --job-name=s1-layer-target
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=10:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/layer-target-%j.log
set -euo pipefail

ARM=${1:?intermediate-only|final-target|baseline}
MODE=${2:?smoke|full|probe}
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
CAMPAIGN=$ROOT/stage1-layer-target-20260916
case "$ARM" in intermediate-only|final-target|baseline) ;; *) exit 2 ;; esac
cd "$REPO"
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
export DS_SKIP_CUDA_CHECK=1 PYTHONPATH="$REPO/src" HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLM_DISABLE_CUDNN_SDPA=1
mkdir -p "$CAMPAIGN/$ARM" "$ROOT/logs"
if [[ $MODE == probe ]]; then
  RUN=$CAMPAIGN/$ARM/full
  if [[ $ARM == baseline ]]; then
    RUN=$ROOT/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise
  fi
  torchrun --standalone --nproc_per_node=4 devtools/imagenet_vision_distill_probe.py "$RUN" \
    --step 12520 --imagenet-root /gpfs/datasets/imagenet \
    --output-dir "$CAMPAIGN/$ARM/imagenet-all-native-layers" --all-native-layers \
    --results-name results.json --state-name attentive_state.pt --epochs 1 \
    --batch-size 128 --val-batch-size 128 --gradient-accumulation-steps 8 \
    --lr 1e-3 --weight-decay 0.01 --workers 8 --seed 0
  exit
fi
CONFIG=exp-native-qwen3-arm-e-$ARM-imagenet-s1
if [[ $ARM == baseline ]]; then
  [[ $MODE == smoke ]] || exit 2
  CONFIG=exp-native-qwen3-siglip2-naflex-visual-attention-copy-layerwise-imagenet-s1
fi
EXTRA=()
if [[ $MODE == smoke ]]; then
  EXTRA=(trainer.max_steps=4 trainer.save_steps=4 trainer.milestone_save_steps=[]
    trainer.output_dir="$CAMPAIGN/$ARM/smoke-no-cudnn" trainer.report_to=none
    model.visual_distill.visualization_steps=0)
elif [[ $MODE != full ]]; then
  exit 2
fi
export WANDB_PROJECT=small-vlm WANDB_RUN_GROUP=stage1-layer-target-20260916
export WANDB_RUN_ID="s1layertarget20260916${ARM//-/}" WANDB_RESUME=allow
export WANDB_NAME="stage1-layer-target/$ARM" WANDB_DIR="$ROOT/wandb"
torchrun --standalone --nproc_per_node=4 devtools/run_vlm_with_sdpa_backend.py -cn "$CONFIG" \
  'hydra.run.dir=${trainer.output_dir}/hydra' "${EXTRA[@]}"
if [[ $MODE == smoke ]]; then
  python - "$CAMPAIGN/$ARM/smoke-no-cudnn/checkpoint-4" "$ARM" <<'PY'
import json
import sys
from pathlib import Path
import torch
from safetensors import safe_open

root, arm = Path(sys.argv[1]), sys.argv[2]
manifest = json.loads((root / "vision_distill_config.json").read_text())
assert json.loads((root / "trainer_state.json").read_text())["global_step"] == 4
assert manifest["layerwise_distillation"]["weight"] == 0.2
assert manifest.get("final_loss_weight", 1.0) == (0.0 if arm == "intermediate-only" else 1.0)
assert manifest["layerwise_distillation"].get("target", "matched_blocks") == (
    "final" if arm == "final-target" else "matched_blocks"
)
with safe_open(root / "model.safetensors", framework="pt", device="cpu") as weights:
    for name in weights.keys():
        assert torch.isfinite(weights.get_tensor(name)).all(), name
    changed = {}
    for layer in (0, 27):
        stem = f"model.layers.{layer}.self_attn.v_proj"
        changed[layer] = not torch.equal(weights.get_tensor(stem + ".weight"),
                                        weights.get_tensor(stem + ".proj_visual.weight"))
    assert changed[0], "first-layer visual V did not train"
    assert changed[27] == (arm != "intermediate-only"), changed
print("SMOKE_CONTRACT_VERIFIED", arm, changed, flush=True)
PY
fi
