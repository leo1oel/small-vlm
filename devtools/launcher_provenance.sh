# shellcheck shell=bash
# Sourced by the training and evaluation launchers (audit 3, section 3.13).
#
# write_provenance <dir>
#   Records what this job runs into <dir>: env-torch-<job>.txt with the commit,
#   the number of modified tracked files, the Python environment and the
#   torch/CUDA/cuDNN/NCCL versions, and env-freeze-<job>.txt with the package
#   list. Needs REPO and the job's python on PATH.

write_provenance() {
  local dir="$1" job="${SLURM_JOB_ID:-local}"
  mkdir -p "$dir"
  uv pip freeze --python "$(command -v python)" > "$dir/env-freeze-$job.txt"
  {
    echo "commit=$(git -C "$REPO" rev-parse HEAD) dirty=$(git -C "$REPO" status --porcelain --untracked-files=no | wc -l) python=$(python -c 'import os, sys; print(os.path.realpath(sys.prefix))')"
    # cudnn.version() raises when LD_LIBRARY_PATH shadows the bundled cuDNN with an older one.
    python -c 'import torch
try: cudnn = torch.backends.cudnn.version()
except RuntimeError as error: cudnn = f"unloadable: {error}"
print(torch.__version__, torch.version.cuda, cudnn, torch.cuda.nccl.version() if torch.cuda.is_available() else None)'
  } > "$dir/env-torch-$job.txt"
}
