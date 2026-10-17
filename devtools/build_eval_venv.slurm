#!/usr/bin/env bash
#SBATCH --job-name=build-eval-venv
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# Builds the tier-B benchmark env VLM_EVAL_VENV: lmms-eval v0.7.2 and the exact package
# versions of uv.lock's `eval` and `cluster` groups (torch, transformers, ... as in the
# training env), kept apart from the training env VLM_VENV, which it never touches.
# Installing needs PyPI and GitHub, so submit it where the profile's API shape has
# outbound HTTPS (or run it with bash on a node that has it):
#   devtools/submit.sh api --cpus-per-task=4 --mem=16G --time=01:00:00 devtools/build_eval_venv.slurm
#
# uv.lock pins lmms-eval as an editable clone at a Tillicum path (an editable install keeps
# the extensionless task templates a wheel drops; pyproject.toml's `eval` group comment),
# so instead of `uv sync --group eval` this exports the locked requirements without it,
# installs them (checking every hash the lock has; git sources have none), then installs
# the clone at LMMS_EVAL_SRC (cloned here at tag v0.7.2 when absent) editable and without
# dependencies. Rerun after uv.lock changes.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/devtools/cluster_env.sh"
cd "$REPO"
LMMS_EVAL_TAG=v0.7.2
LMMS_EVAL_SRC=${LMMS_EVAL_SRC:-$VLM_SCRATCH/pkgs/lmms-eval}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$VLM_SCRATCH/uv-cache}
if [[ ! -d "$LMMS_EVAL_SRC/.git" ]]; then
  git clone --depth 1 --branch "$LMMS_EVAL_TAG" https://github.com/EvolvingLMMs-Lab/lmms-eval.git "$LMMS_EVAL_SRC"
fi
tag=$(git -C "$LMMS_EVAL_SRC" describe --tags --exact-match HEAD)
[[ "$tag" == "$LMMS_EVAL_TAG" ]] || { echo "$LMMS_EVAL_SRC is at $tag, not $LMMS_EVAL_TAG" >&2; exit 1; }
[[ -z "$(git -C "$LMMS_EVAL_SRC" status --porcelain)" ]] || { echo "$LMMS_EVAL_SRC has local changes" >&2; exit 1; }
[[ -x "$VLM_EVAL_VENV/bin/python" ]] || uv venv --python 3.13 "$VLM_EVAL_VENV"
REQUIREMENTS=$VLM_EVAL_VENV/requirements-eval.txt
uv export --frozen --no-default-groups --group cluster --group eval \
  --no-emit-project --no-emit-package lmms-eval --output-file "$REQUIREMENTS" > /dev/null
uv pip install --python "$VLM_EVAL_VENV/bin/python" --verify-hashes -r "$REQUIREMENTS"
uv pip install --python "$VLM_EVAL_VENV/bin/python" --no-deps -e "$LMMS_EVAL_SRC"
PYTHONPATH="$REPO/src:$REPO/devtools" "$VLM_EVAL_VENV/bin/python" - <<'PY'
import importlib.metadata as metadata

import lmms_eval
import torch
import transformers

from vlm.inference.lmms_eval import register

register()
assert metadata.version("lmms-eval") == "0.7.2", metadata.version("lmms-eval")
print(
    f"eval env ok: lmms-eval {metadata.version('lmms-eval')} from {lmms_eval.__file__}, "
    f"torch {torch.__version__}, transformers {transformers.__version__}"
)
PY
