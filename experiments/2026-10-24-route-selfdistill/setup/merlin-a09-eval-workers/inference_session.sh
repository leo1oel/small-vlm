#!/usr/bin/env bash
set -euo pipefail
source "$REPO/devtools/cluster_env.sh"
export PYTHONPATH="$(dirname "$UNIT_ENTRY"):$REPO/src:$(dirname "$UNIT_ENTRY")/eval-approved-462646cc:$REPO/devtools"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MPS_STARTED=0
MPS_DIR=
cleanup() {
  if [[ "$MPS_STARTED" == 1 ]]; then echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if (( VLM_EVAL_WORKERS > 1 )) && [[ "${VLM_EVAL_MPS:-1}" != 0 ]] && command -v nvidia-cuda-mps-control >/dev/null && [[ -z "${CUDA_MPS_PIPE_DIRECTORY:-}" ]]; then
  MPS_DIR=$(mktemp -d /tmp/svlm-eval-mps.XXXXXX)
  export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d >/dev/null 2>&1; then MPS_STARTED=1; else unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
fi
export MPS_STARTED
"$VLM_VENV/bin/python" -c 'import json,os;from pathlib import Path;c=json.loads(Path(os.environ["UNIT_CONFIG"]).read_text());p=Path(c["control"])/"worker/mps-public.json";p.write_text(json.dumps({"job_scoped":True,"started":os.environ["MPS_STARTED"]=="1","workers":int(os.environ["VLM_EVAL_WORKERS"]),"fallback":"normal CUDA scheduling when MPS unavailable"})+"\n")'
mapfile -t COMPONENTS < <("$VLM_VENV/bin/python" -c 'import json,os;from pathlib import Path;print("\n".join(json.loads(Path(os.environ["UNIT_CONFIG"]).read_text())["components"]))')
for component in "${COMPONENTS[@]}"; do
  "$VLM_VENV/bin/python" "$UNIT_ENTRY" "$UNIT_CONFIG" "$component"
done
