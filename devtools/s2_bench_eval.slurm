#!/bin/bash
# ============================================================================
# S2 real-benchmark eval harness — ONE campaign-standardized entrypoint.
# Design: data/s2-harness-inv-k7/report.md §3. Build: s2-harness-build-p9.
#
# Measures EVERY finished S1->S2 checkpoint apples-to-apples on the pinned
# campaign benchmark set, through a single fixed inference path (pure AR
# generate(), no training-time losses/masks — all inert at generate() time by
# construction, report §2). One checkpoint in, one normalized results row out.
#
# Invocation contract (all config is env-in, results-out; NO per-arm flags —
# the ONLY thing that varies between arms is CKPT):
#   CKPT=/gscratch/scrubbed/leoym/mdv2-runs/mdv2-ce-s2/checkpoint-11905 \
#   ARM=mdv2-ce \
#     sbatch devtools/s2_bench_eval.slurm
#
# Optional overrides (default to the pinned campaign config; change ONLY with a
# firstmate ruling — changing any of these breaks cross-arm comparability):
#   TASKS          - default "vmcbench,pope,mmvp,mmstar"  (the campaign set)
#   LIMIT          - default ""  (full set; set e.g. 8 for a smoke run ONLY)
#   OUT_ROOT       - default <main-checkout>/logs/s2_bench  (raw lmms-eval JSON)
#   CAMPAIGN_JSONL - default ${OUT_ROOT}/campaign.jsonl     (normalized rows)
# For a smoke, redirect OUT_ROOT/CAMPAIGN_JSONL to scratch and override the
# SLURM logs, so the canonical campaign store is never touched, e.g.:
#   CKPT=... ARM=... LIMIT=8 OUT_ROOT=/scratch/... CAMPAIGN_JSONL=/scratch/x.jsonl \
#     sbatch --output=/scratch/smoke_%j.log --error=/scratch/smoke_%j.log \
#            devtools/s2_bench_eval.slurm
# ============================================================================
#SBATCH --job-name=s2-bench-eval
#SBATCH --partition=ckpt-all
#SBATCH --account=cse-ckpt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=/mmfs1/gscratch/krishna/leoym/small-vlm/logs/s2_bench_%j.log
#SBATCH --error=/mmfs1/gscratch/krishna/leoym/small-vlm/logs/s2_bench_%j.log

set -euo pipefail

# --- pinned campaign config (the whole point of the harness) ----------------
CAMPAIGN_TASKS="vmcbench,pope,mmvp,mmstar"     # PIN: the standard set (§3.2)
LMMS_EVAL_PIN="0.7.2"                           # PIN: exact tag, NOT floating main (§2 leak #1)
# MMStar dataset revision is not pinned inside the lmms-eval task YAML; with
# HF_HUB_OFFLINE=1 the run is pinned to the cached Lin-Chen/MMStar snapshot
# (see AGENTS.md "S2 real-benchmark eval harness" for the cached commit).
# ---------------------------------------------------------------------------

# Resolve the repo root. Under SLURM, BASH_SOURCE points at the SPOOLED copy of
# this script (/var/spool/slurmd/...), NOT the submission tree, so derive it
# from SLURM_SUBMIT_DIR (the dir you ran `sbatch` from — the repo root by
# convention); fall back to the script location for direct (non-SLURM) runs.
# Override with REPO=... to run against a different checkout.
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    REPO="${REPO:-$SLURM_SUBMIT_DIR}"
else
    REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
fi
cd "$REPO"
source .venv/bin/activate

type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load cuda/12.9.1
export DS_SKIP_CUDA_CHECK=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE=/gscratch/krishna/leoym/hf_cache/datasets
# lmms-eval silently redirects HF_DATASETS_CACHE to node-local scratch when it
# detects a remote (GPFS) filesystem ("file-lock safety"), which is empty on
# compute nodes and breaks offline runs. LMMS_EVAL_DATASETS_CACHE is its
# explicit, unconditional override.
export LMMS_EVAL_DATASETS_CACHE=/gscratch/krishna/leoym/hf_cache/datasets

CKPT="${CKPT:?set CKPT to a finished S1->S2 checkpoint dir}"
[[ "${CKPT}" = /* ]] || CKPT="${REPO}/${CKPT}"
ARM="${ARM:-$(basename "$(dirname "${CKPT}")")}"   # arm label = parent dir name unless given
STEP="$(basename "${CKPT}" | sed 's/checkpoint-//')"
TASKS="${TASKS:-${CAMPAIGN_TASKS}}"
LIMIT="${LIMIT:-}"
OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/leoym/small-vlm/logs/s2_bench}"
CAMPAIGN_JSONL="${CAMPAIGN_JSONL:-${OUT_ROOT}/campaign.jsonl}"
OUT="${OUT_ROOT}/${ARM}__checkpoint-${STEP}"
mkdir -p "${OUT}" "$(dirname "${CAMPAIGN_JSONL}")"

# FIXED inference path — identical for every arm (§3.3). No image_aspect_ratio
# (encoder-free only), no conv_mode override (the adapter reads
# conversation_version from the checkpoint config and FAILS LOUD if absent),
# sdpa attention (load_model auto-upgrades ONLY the img2q_window arm to
# sdpa_xmodal — recorded in the fingerprint, §2 leak #3), bf16, greedy
# task-pinned generation_kwargs (no --gen_kwargs). max_new_tokens is the
# adapter fallback used only when a task omits its own.
MODEL_ARGS="pretrained=${CKPT},bf16=True,attn_implementation=sdpa,max_new_tokens=1024"

echo "[s2-bench] node=$(hostname) arm=${ARM} step=${STEP} ckpt=${CKPT}"
echo "[s2-bench] tasks=${TASKS} limit='${LIMIT}' lmms_eval_pin=${LMMS_EVAL_PIN} git=$(git rev-parse --short HEAD)"
echo "[s2-bench] out=${OUT} campaign=${CAMPAIGN_JSONL}"

# HARD-FAIL if the installed lmms-eval is not the pinned tag (§Q1). Two arms
# measured on different framework versions are not a controlled comparison.
python - "$LMMS_EVAL_PIN" <<'PY'
import sys, importlib.metadata as md
want = sys.argv[1].lstrip("v")
try:
    have = md.version("lmms-eval")
except md.PackageNotFoundError:
    sys.exit(
        f"[s2-bench] FATAL: lmms-eval is not installed but the harness pins "
        f"{want}. Sync the eval group first:  uv sync --group eval"
    )
if have != want:
    sys.exit(
        f"[s2-bench] FATAL: lmms-eval {have} installed but the harness pins "
        f"{want}. Cross-arm comparability requires the exact pin. Fix the "
        f"environment (uv sync --group eval) or update the pin in pyproject.toml "
        f"+ this script (with a firstmate ruling — every arm must be re-measured)."
    )
print(f"[s2-bench] lmms-eval {have} == pin {want}  OK")
PY

LIMIT_ARG=(); [ -n "${LIMIT}" ] && LIMIT_ARG=(--limit "${LIMIT}")

python -u devtools/run_lmms_eval.py \
    --model small-vlm \
    --model_args "${MODEL_ARGS}" \
    --tasks "${TASKS}" \
    --batch_size 1 \
    --log_samples \
    --output_path "${OUT}" \
    "${LIMIT_ARG[@]}"

# Normalize lmms-eval JSON -> one campaign results row + assembly fingerprint.
python -u devtools/s2_collect.py \
    --result-dir "${OUT}" \
    --arm "${ARM}" \
    --step "${STEP}" \
    --ckpt "${CKPT}" \
    --lmms-eval-pin "${LMMS_EVAL_PIN}" \
    --append "${CAMPAIGN_JSONL}"

echo "END TIME: $(date)"
