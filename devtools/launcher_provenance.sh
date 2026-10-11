# shellcheck shell=bash
# Sourced by the training and evaluation launchers (audit 3, section 3.13).
#
# write_provenance <dir>
#   Records what this job runs into <dir>: env-torch-<job>.txt with the commit,
#   the number of modified tracked files, the Python environment, the
#   torch/CUDA/cuDNN/NCCL versions, and the cluster profile, host and GPU model
#   (results from different clusters are only compared through a matched anchor
#   run, docs/experiment-workflow.md), and env-freeze-<job>.txt with the package
#   list. Needs REPO and the job's python on PATH.

write_provenance() {
  local dir="$1" job="${SLURM_JOB_ID:-local}" gpus=""
  # "4 x NVIDIA H200"; nvidia-smi prints its errors to stdout, so keep only a clean run.
  if gpus="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"; then
    gpus="$(sort <<<"$gpus" | uniq -c | awk '{n=$1; $1=""; printf "%s%d x%s", sep, n, $0; sep="; "}')"
  else
    gpus=""
  fi
  mkdir -p "$dir"
  uv pip freeze --python "$(command -v python)" > "$dir/env-freeze-$job.txt"
  {
    echo "commit=$(git -C "$REPO" rev-parse HEAD) dirty=$(git -C "$REPO" status --porcelain --untracked-files=no | wc -l) python=$(python -c 'import os, sys; print(os.path.realpath(sys.prefix))')"
    # cudnn.version() raises when LD_LIBRARY_PATH shadows the bundled cuDNN with an older one.
    python -c 'import torch
try: cudnn = torch.backends.cudnn.version()
except RuntimeError as error: cudnn = f"unloadable: {error}"
print(torch.__version__, torch.version.cuda, cudnn, torch.cuda.nccl.version() if torch.cuda.is_available() else None)'
    echo "cluster=${VLM_CLUSTER:-unset} host=$(hostname) gpus=${gpus:-none}"
  } > "$dir/env-torch-$job.txt"
}
