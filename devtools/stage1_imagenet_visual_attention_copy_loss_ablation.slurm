#!/usr/bin/env bash
#SBATCH --job-name=vd-attn-loss
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=08:00:00
# Account, partition, QOS and the log path come from the sbatch line: $VLM_SBATCH_TRAIN
# from the cluster profile plus --output (docs/clusters/TEMPLATE.md).

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT
: "${ATTENTION_LOSS_EXPERIMENT:?set ATTENTION_LOSS_EXPERIMENT}"

case "$ATTENTION_LOSS_EXPERIMENT" in
  cosine-final) LABEL=visual-attention-copy-cosine ;;
  cosine-layerwise) LABEL=visual-attention-copy-layerwise-cosine ;;
  mse-final) LABEL=visual-attention-copy-mse ;;
  mse-layerwise) LABEL=visual-attention-copy-layerwise-mse ;;
  standardized-mse-final) LABEL=visual-attention-copy-online-standardized-mse ;;
  standardized-mse-layerwise) LABEL=visual-attention-copy-layerwise-online-standardized-mse ;;
  cosine-mse-final) LABEL=visual-attention-copy-cosine-mse ;;
  cosine-mse-layerwise) LABEL=visual-attention-copy-layerwise-cosine-mse ;;
  *)
    echo "unsupported ATTENTION_LOSS_EXPERIMENT=$ATTENTION_LOSS_EXPERIMENT" >&2
    exit 2
    ;;
esac

CONFIG="exp-native-qwen3-siglip2-naflex-$LABEL-imagenet-s1"
RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-$LABEL"

cd "$REPO"
source "$VLM_VENV/bin/activate"
vlm_load_secrets
vlm_load_modules

export DS_SKIP_CUDA_CHECK=1
export PYTHONPATH="$REPO/src"
export HF_HOME="$VLM_HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Named and tagged like every training run; the id follows the run directory,
# so a requeued job resumes its own W&B run and no other.
vlm_wandb_env "$ROOT/wandb" "$LABEL" vd-imagenet-siglip2-naflex-attention-loss-ablation
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"

echo "[stage1-$LABEL] start=$(date -Is) node=$(hostname) experiment=$ATTENTION_LOSS_EXPERIMENT target_step=12520"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn "$CONFIG" \
  trainer.output_dir="$RUN" hydra.run.dir="$RUN/hydra"
echo "[stage1-$LABEL] end=$(date -Is)"
