#!/usr/bin/env bash
#SBATCH --job-name=vlm-arm-b-imagenet
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/campaign-10ep-arm-b-%j.log
#SBATCH --error=/gpfs/scrubbed/jiawei/vision-distill-stage1/logs/campaign-10ep-arm-b-%j.log

set -euo pipefail

REPO=/gpfs/projects/krishna/jiaweigu/small-vlm
RUN=/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-b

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
export WANDB_JOB_TYPE=arm-b
export WANDB_NAME=arm-b/distillation
export WANDB_TAGS=imagenet,arm-b,training,vision-distill,siglip2-naflex,28-layer,10ep,random-init
export WANDB_RUN_ID=s2nim10b20260812
export WANDB_RESUME=allow
export WANDB_DIR=/gpfs/scrubbed/jiawei/vision-distill-stage1/wandb
mkdir -p "$RUN" "$WANDB_DIR" /gpfs/scrubbed/jiawei/vision-distill-stage1/logs

echo "[stage1-imagenet] start=$(date -Is) node=$(hostname) arm=B init=random target_step=12520"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python -u -m torch.distributed.run \
  --standalone \
  --nproc_per_node 4 \
  -m vlm -cn exp-native-qwen3-siglip2-naflex-arm-b-imagenet-s1
echo "[stage1-imagenet] end=$(date -Is)"
