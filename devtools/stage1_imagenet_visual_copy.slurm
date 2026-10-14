#!/usr/bin/env bash
#SBATCH --job-name=vlm-visual-copy
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
# Both 10-epoch ImageNet arms need 6.1-6.8 h and timed out at 6 h; Slurm does not requeue a TIMEOUT.
#SBATCH --time=08:00:00
# Account, partition, QOS and the log path come from the sbatch line: $VLM_SBATCH_TRAIN
# from the cluster profile plus --output (docs/clusters/TEMPLATE.md).

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/devtools/cluster_env.sh"
ROOT=$VLM_RUNS_ROOT
: "${STAGE1_ARM:?submit with STAGE1_ARM=C_COPY or STAGE1_ARM=E}"

case "$STAGE1_ARM" in
  C_COPY)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-imagenet-s1
    RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy"
    JOB_TYPE=arm-c-copy
    ;;
  E)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-imagenet-s1
    RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy"
    JOB_TYPE=arm-e-attn-copy
    ;;
  *)
    echo "STAGE1_ARM must be C_COPY or E, got $STAGE1_ARM" >&2
    exit 2
    ;;
esac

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
vlm_wandb_env "$ROOT/wandb" "$JOB_TYPE" vd-imagenet-siglip2-naflex-10ep
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"
source devtools/launcher_provenance.sh
write_provenance "$RUN"

echo "[stage1-imagenet] start=$(date -Is) node=$(hostname) arm=$STAGE1_ARM target_step=12520"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn "$CONFIG" \
  trainer.output_dir="$RUN" hydra.run.dir="$RUN/hydra"
echo "[stage1-imagenet] end=$(date -Is)"
