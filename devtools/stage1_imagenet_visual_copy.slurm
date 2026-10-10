#!/usr/bin/env bash
#SBATCH --job-name=vlm-visual-copy
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
# Both 10-epoch ImageNet arms need 6.1-6.8 h and timed out at 6 h; Slurm does not requeue a TIMEOUT.
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/visual-copy-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/visual-copy-%j.log

set -euo pipefail

REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1
: "${STAGE1_ARM:?submit with STAGE1_ARM=C_COPY or STAGE1_ARM=E}"

case "$STAGE1_ARM" in
  C_COPY)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-c-copy-imagenet-s1
    RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-c-copy"
    JOB_TYPE=arm-c-copy
    NAME=arm-c-copy/distillation
    TAGS=imagenet,arm-c-copy,training,vision-distill,siglip2-naflex,28-layer,10ep,text-copy-init,visual-ffn,visual-norm
    RUN_ID=s2nim10ccopy20260813
    ;;
  E)
    CONFIG=exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-imagenet-s1
    RUN="$ROOT/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy"
    JOB_TYPE=arm-e-attn-copy
    NAME=arm-e-attn-copy/distillation
    TAGS=imagenet,arm-e,training,vision-distill,siglip2-naflex,28-layer,10ep,text-copy-init,visual-attention
    RUN_ID=s2nim10eattncopy20260813
    ;;
  *)
    echo "STAGE1_ARM must be C_COPY or E, got $STAGE1_ARM" >&2
    exit 2
    ;;
esac

cd "$REPO"
source .venv/bin/activate
set -a
source .env >/dev/null 2>&1
set +a
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0

export DS_SKIP_CUDA_CHECK=1
export PYTHONPATH="$REPO/src"
export HF_HOME=/gpfs/scrubbed/jiawei/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=small-vlm
export WANDB_RUN_GROUP=vd-imagenet-siglip2-naflex-10ep
export WANDB_JOB_TYPE="$JOB_TYPE"
export WANDB_NAME="$NAME"
export WANDB_TAGS="$TAGS"
export WANDB_RUN_ID="$RUN_ID"
export WANDB_RESUME=allow
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$RUN" "$WANDB_DIR" "$ROOT/logs"
source devtools/launcher_provenance.sh
write_provenance "$RUN"

echo "[stage1-imagenet] start=$(date -Is) node=$(hostname) arm=$STAGE1_ARM target_step=12520"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn "$CONFIG"
echo "[stage1-imagenet] end=$(date -Is)"
