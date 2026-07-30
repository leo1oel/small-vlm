#!/bin/bash
#SBATCH --job-name=visual-next-s1
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=700G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/visual_next_%j.log
#SBATCH --error=logs/visual_next_%j.log

# Four-rank smoke/continuity launcher. CAMPAIGN_MODE is mandatory:
#   smoke           isolated 20-step run, no saves
#   resume-create   fresh isolated run ending with full checkpoint-10
#   resume-continue validated checkpoint-10 -> checkpoint-20
#   formal          fail-closed until a separate sealed config/signature exists
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "${REPO}"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export DS_SKIP_CUDA_CHECK=1

[[ "${GRAD_PROBE:-0}" != 1 ]] || {
  echo "GRAD_PROBE=1 is forbidden here; use visual_next_grad_probe.slurm" >&2
  exit 2
}
: "${CAMPAIGN_MODE:?smoke|resume-create|resume-continue|formal}"
: "${CONFIG_NAME:?set one visual-next arm config name}"
: "${VLM_STAGE1_WDS:?set the absolute local Bee WDS directory}"
: "${VISUAL_NEXT_OUTPUT_ROOT:?set the campaign output root}"
[[ "${VLM_STAGE1_WDS}" = /* && -d "${VLM_STAGE1_WDS}" ]] || {
  echo "VLM_STAGE1_WDS must be an existing absolute directory" >&2
  exit 2
}
[[ "${VISUAL_NEXT_OUTPUT_ROOT}" = /* ]] || {
  echo "VISUAL_NEXT_OUTPUT_ROOT must be absolute" >&2
  exit 2
}

PRESMOKE_CONFIGS=(
  exp-visual-next-c-nce-s1 exp-visual-next-c-nl-s1
  exp-visual-next-n-nce-s1 exp-visual-next-n-nl-s1
)
contains_config() {
  local candidate
  for candidate in "${PRESMOKE_CONFIGS[@]}"; do
    [[ "$1" == "${candidate}" ]] && return 0
  done
  return 1
}
validate_checkpoint() {
  local checkpoint="$1" expected_step="$2"
  [[ "${checkpoint}" == "${RUN_DIR}"/checkpoint-* ]] || {
    echo "checkpoint must be inside ${RUN_DIR}" >&2; return 1
  }
  python devtools/validate_visual_next_checkpoint.py "${checkpoint}" "${expected_step}" --world-size 4
}

RESTART="${SLURM_RESTART_COUNT:-0}"
overrides=(dataset.num_workers=8)
resume_checkpoint=""
case "${CAMPAIGN_MODE}" in
  smoke)
    contains_config "${CONFIG_NAME}" || { echo "unsupported presmoke config" >&2; exit 2; }
    RUN_DIR="${VISUAL_NEXT_OUTPUT_ROOT}/smoke/${CONFIG_NAME}/job-${SLURM_JOB_ID}-${RESTART}"
    mkdir -p "$(dirname "${RUN_DIR}")"
    mkdir "${RUN_DIR}" # atomic, fail if this attempt already exists
    overrides+=(trainer.max_steps=20 trainer.save_strategy=no
      trainer.milestone_save_steps=[] trainer.report_to=none)
    ;;
  resume-create)
    contains_config "${CONFIG_NAME}" || { echo "unsupported presmoke config" >&2; exit 2; }
    RUN_DIR="${VISUAL_NEXT_OUTPUT_ROOT}/resume/${CONFIG_NAME}"
    mkdir -p "$(dirname "${RUN_DIR}")"
    mkdir "${RUN_DIR}" # atomic initial creation; never reuse an arbitrary directory
    overrides+=(trainer.max_steps=10 trainer.save_strategy=steps trainer.save_steps=10
      trainer.milestone_save_steps=[] trainer.save_total_limit=null trainer.save_only_model=false
      trainer.report_to=none)
    ;;
  resume-continue)
    contains_config "${CONFIG_NAME}" || { echo "unsupported presmoke config" >&2; exit 2; }
    RUN_DIR="${VISUAL_NEXT_OUTPUT_ROOT}/resume/${CONFIG_NAME}"
    resume_checkpoint="${RUN_DIR}/checkpoint-10"
    validate_checkpoint "${resume_checkpoint}" 10
    overrides+=(trainer.max_steps=20 trainer.save_strategy=steps trainer.save_steps=10
      trainer.milestone_save_steps=[] trainer.save_total_limit=null trainer.save_only_model=false
      trainer.resume_from_checkpoint="${resume_checkpoint}" trainer.report_to=none)
    ;;
  formal)
    [[ "${CONFIG_NAME}" == exp-visual-next-*-s1-sealed ]] || {
      echo "formal mode requires a separately sealed *-s1-sealed config" >&2; exit 2
    }
    SEALED_CONFIG="src/vlm/config/${CONFIG_NAME}.yaml"
    SEALED_SIGNATURE="devtools/visual_next_formal.sha256"
    [[ -f "${SEALED_CONFIG}" && -f "${SEALED_SIGNATURE}" ]] || {
      echo "formal launch blocked: sealed config/signature does not exist" >&2; exit 2
    }
    sha256sum --check --status "${SEALED_SIGNATURE}" || {
      echo "formal launch blocked: sealed signature mismatch" >&2; exit 2
    }
    [[ -z "$(git status --porcelain)" ]] || {
      echo "formal runs require a clean git tree" >&2; exit 2
    }
    : "${VISUAL_NEXT_QUOTA_VERIFIED_TIB:?formal mode requires verified quota in TiB}"
    awk -v quota="${VISUAL_NEXT_QUOTA_VERIFIED_TIB}" 'BEGIN { exit !(quota + 0 >= 1.5) }' || {
      echo "formal retention needs ~1.12 TiB; verified quota must be >=1.5 TiB" >&2; exit 2
    }
    RUN_DIR="${VISUAL_NEXT_OUTPUT_ROOT}/formal/${CONFIG_NAME}"
    if [[ "${RESTART}" -gt 0 && -z "${RESUME_CHECKPOINT:-}" ]]; then
      echo "formal automatic requeue is blocked pending sealed newest-complete selection; set an explicit validated RESUME_CHECKPOINT" >&2
      exit 2
    fi
    if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
      resume_checkpoint="${RESUME_CHECKPOINT}"
      step="${resume_checkpoint##*/checkpoint-}"
      [[ "${step}" =~ ^[1-9][0-9]*$ ]] || { echo "rejecting checkpoint-0/nonpositive resume" >&2; exit 2; }
      validate_checkpoint "${resume_checkpoint}" "${step}"
      overrides+=(trainer.resume_from_checkpoint="${resume_checkpoint}")
    else
      mkdir -p "$(dirname "${RUN_DIR}")"
      mkdir "${RUN_DIR}" # atomic formal initial creation
    fi
    ;;
  *) echo "CAMPAIGN_MODE must be smoke|resume-create|resume-continue|formal" >&2; exit 2 ;;
esac

ATTEMPT_DIR="${RUN_DIR}/attempt-${SLURM_JOB_ID}-${RESTART}"
mkdir "${ATTEMPT_DIR}" # fail closed rather than overwrite stale audit artifacts
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DS_SKIP_CUDA_CHECK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR="$(hostname)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
export RDZV_ID="visual-next-${SLURM_JOB_ID}-${RESTART}"
export ATTEMPT_DIR

# Immutable per-attempt audit: metadata hashes plus tar name/size/mtime identity,
# never a hash of the hundreds of GiB of tar payloads.
git rev-parse HEAD > "${ATTEMPT_DIR}/git-sha.txt"
git status --porcelain=v1 > "${ATTEMPT_DIR}/git-status.txt"
cp uv.lock "${ATTEMPT_DIR}/uv.lock"
cp devtools/visual_next_campaign.slurm "${ATTEMPT_DIR}/launcher.slurm"
stat -L "${VLM_STAGE1_WDS}" > "${ATTEMPT_DIR}/data-stat.txt"
find "${VLM_STAGE1_WDS}" -type f \
  \( -name '*.tar' -o -name '*.tar.gz' -o -name '*.tar.zst' \) \
  -printf '%P\t%s\t%T@\n' | LC_ALL=C sort > "${ATTEMPT_DIR}/tar-shards.tsv"
wc -l < "${ATTEMPT_DIR}/tar-shards.tsv" > "${ATTEMPT_DIR}/tar-shard-count.txt"
sha256sum "${ATTEMPT_DIR}/tar-shards.tsv" > "${ATTEMPT_DIR}/tar-shards.sha256"
find "${VLM_STAGE1_WDS}" -maxdepth 2 -type f \
  \( -iname '*manifest*' -o -iname '*.idx' -o -iname '*.index' -o -name 'dataset.yaml' \) \
  -print0 | sort -z | xargs -0 -r sha256sum > "${ATTEMPT_DIR}/data-metadata-sha256.txt"
if [[ -d "${VLM_STAGE1_WDS}/.nv-meta" ]]; then
  find "${VLM_STAGE1_WDS}/.nv-meta" -type f -printf '%P\t%s\t%T@\n' | LC_ALL=C sort \
    > "${ATTEMPT_DIR}/nv-meta-stat.tsv"
  find "${VLM_STAGE1_WDS}/.nv-meta" -type f -print0 | sort -z | xargs -0 -r sha256sum \
    > "${ATTEMPT_DIR}/nv-meta-sha256.txt"
else
  : > "${ATTEMPT_DIR}/nv-meta-stat.tsv"
  : > "${ATTEMPT_DIR}/nv-meta-sha256.txt"
fi
printf '%s\n' "${VLM_STAGE1_WDS}" > "${ATTEMPT_DIR}/data-path.txt"
printf '%q ' srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=1 --cpus-per-task=8 \
  --cpu-bind=cores python -m torch.distributed.run --nnodes=4 --nproc_per_node=1 \
  --rdzv_backend=c10d --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  --rdzv-id="${RDZV_ID}" -m vlm -cn "${CONFIG_NAME}" \
  trainer.output_dir="${RUN_DIR}" hydra.run.dir="${RUN_DIR}/hydra-${SLURM_JOB_ID}-${RESTART}" \
  "${overrides[@]}" > "${ATTEMPT_DIR}/command.txt"
printf '\n' >> "${ATTEMPT_DIR}/command.txt"
python -m vlm -cn "${CONFIG_NAME}" --cfg job "${overrides[@]}" \
  > "${ATTEMPT_DIR}/composed-config.yaml"

echo "mode=${CAMPAIGN_MODE} config=${CONFIG_NAME} run=${RUN_DIR} attempt=${ATTEMPT_DIR}"
echo "rdzv=${MASTER_ADDR}:${MASTER_PORT}/${RDZV_ID} data=${VLM_STAGE1_WDS}"
srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=1 --cpus-per-task=8 \
  --cpu-bind=cores bash -c '
  python - <<"PY"
import os
import pathlib
import time
import torch

rank = int(os.environ["SLURM_PROCID"])
affinity = sorted(os.sched_getaffinity(0))
assert len(affinity) == 8, f"rank {rank}: expected 8 CPUs, got {affinity}"
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
assert torch.cuda.device_count() == 1, f"rank {rank}: visible={visible!r} count={torch.cuda.device_count()}"
device = torch.cuda.current_device()
props = torch.cuda.get_device_properties(device)
host = os.uname().nodename
print(f"preflight host={host} rank={rank} cpus={affinity} visible={visible} "
      f"current_device={device} gpu={props.name} uuid={props.uuid}", flush=True)
root = pathlib.Path(os.environ["ATTEMPT_DIR"])
(root / f"affinity-rank{rank}.txt").write_text(",".join(map(str, affinity)))
(root / f"uuid-rank{rank}.txt").write_text(str(props.uuid))
marker = root / "affinity-ok"
if rank == 0:
    affinity_paths = [root / f"affinity-rank{i}.txt" for i in range(4)]
    uuid_paths = [root / f"uuid-rank{i}.txt" for i in range(4)]
    deadline = time.time() + 60
    paths = affinity_paths + uuid_paths
    while not all(path.exists() for path in paths) and time.time() < deadline: time.sleep(0.1)
    assert all(path.exists() for path in paths), "timed out collecting CPU/GPU identities"
    sets = [set(map(int, path.read_text().split(","))) for path in affinity_paths]
    assert all(len(cpus) == 8 for cpus in sets) and len(set().union(*sets)) == 32, sets
    uuids = [path.read_text() for path in uuid_paths]
    assert len(set(uuids)) == 4, f"GPU UUIDs overlap: {uuids}"
    marker.write_text("four disjoint 8-core sets and four unique GPU UUIDs verified\n")
else:
    deadline = time.time() + 60
    while not marker.exists() and time.time() < deadline: time.sleep(0.1)
    assert marker.exists(), "rank 0 did not verify CPU affinities"
PY
  exec python -u -m torch.distributed.run --nnodes=4 --nproc_per_node=1 \
    --node_rank="${SLURM_PROCID}" --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" --rdzv-id="${RDZV_ID}" \
    -m vlm -cn "${CONFIG_NAME}" trainer.output_dir="${RUN_DIR}" \
    hydra.run.dir="${RUN_DIR}/hydra-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}" "$@"
' _ "${overrides[@]}"
