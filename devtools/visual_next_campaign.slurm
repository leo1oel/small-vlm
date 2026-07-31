#!/bin/bash
#SBATCH --job-name=visual-next-s1
#SBATCH --partition=gpu-h200
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=logs/visual_next_%j.log
#SBATCH --error=logs/visual_next_%j.log

# Two-rank smoke/continuity/formal launcher. CAMPAIGN_MODE is mandatory:
#   smoke           isolated 20-step run, no saves
#   resume-create   fresh isolated run ending with full checkpoint-10
#   resume-continue validated checkpoint-10 -> checkpoint-20
#   formal          sealed 4M OneVision run, with validated requeue resume
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "${REPO}"
type module &>/dev/null || source /usr/share/lmod/lmod/init/bash
module load gcc/13.4.0 cuda/13.0.0
source .venv/bin/activate
export DS_SKIP_CUDA_CHECK=1
# This launcher requires an absolute local WDS path. Avoid parsing the Azure MSC
# profile (and therefore requiring unrelated Azure credentials) for local EPath.
export MSC_CONFIG=/dev/null

[[ "${GRAD_PROBE:-0}" != 1 ]] || {
  echo "GRAD_PROBE=1 is forbidden here; use visual_next_grad_probe.slurm" >&2
  exit 2
}
: "${CAMPAIGN_MODE:?smoke|resume-create|resume-continue|formal}"
: "${CONFIG_NAME:?set one visual-next arm config name}"
: "${VLM_STAGE1_WDS:?set the absolute local OneVision-1.5 Mid-Training WDS directory}"
: "${VISUAL_NEXT_OUTPUT_ROOT:?set the campaign output root}"
: "${HF_HOME:?set an absolute persistent Hugging Face cache outside HOME}"
[[ "${HF_HOME}" = /* && "${HF_HOME}" != "${HOME}" && "${HF_HOME}" != "${HOME}"/* ]] || {
  echo "HF_HOME must be an absolute cache outside HOME" >&2
  exit 2
}
[[ "${VLM_STAGE1_WDS}" = /* && -d "${VLM_STAGE1_WDS}" ]] || {
  echo "VLM_STAGE1_WDS must be an existing absolute directory" >&2
  exit 2
}
[[ "${VISUAL_NEXT_OUTPUT_ROOT}" = /* ]] || {
  echo "VISUAL_NEXT_OUTPUT_ROOT must be absolute" >&2
  exit 2
}
[[ "${VISUAL_NEXT_OUTPUT_ROOT}" != "${HOME}" && "${VISUAL_NEXT_OUTPUT_ROOT}" != "${HOME}"/* ]] || {
  echo "VISUAL_NEXT_OUTPUT_ROOT must be outside HOME" >&2
  exit 2
}
export XDG_CACHE_HOME="${HF_HOME}/xdg"
export TORCH_HOME="${HF_HOME}/torch"
export TRITON_CACHE_DIR="${HF_HOME}/triton/${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}"
export WANDB_CACHE_DIR="${HF_HOME}/wandb"

CAMPAIGN_CONFIGS=(
  exp-visual-next-c-nce-s1 exp-visual-next-c-nl-s1
  exp-visual-next-n-nce-s1 exp-visual-next-n-nl-s1
)
contains_config() {
  local candidate
  for candidate in "${CAMPAIGN_CONFIGS[@]}"; do
    [[ "$1" == "${candidate}" ]] && return 0
  done
  return 1
}
validate_checkpoint() {
  local checkpoint="$1" expected_step="$2"
  [[ "${checkpoint}" == "${RUN_DIR}"/checkpoint-* ]] || {
    echo "checkpoint must be inside ${RUN_DIR}" >&2; return 1
  }
  python devtools/validate_visual_next_checkpoint.py "${checkpoint}" "${expected_step}" --world-size 2
}
validate_formal_data() {
  local data_root="/gpfs/scrubbed/jiawei/visual-next-onevision-stage1-4m"
  local manifest_sha="cd296adb0329920a77513406e98c67c8bc73365f36574a1c72decdd8e7a7518c"
  local complete_sha="8a632cbc1b5d53e1d08430f9919ffcdb6b9d442a49fec460376fd6516b165a88"
  [[ "$(realpath "${VLM_STAGE1_WDS}")" == "$(realpath "${data_root}/train-wds")" ]] || {
    echo "formal data must be the sealed OneVision 4M train-wds" >&2; return 1
  }
  [[ ! -e "${data_root}/.finalizing" ]] || {
    echo "formal data finalizer is still active" >&2; return 1
  }
  echo "${manifest_sha}  ${data_root}/source-manifest.json" | sha256sum -c -
  echo "${complete_sha}  ${data_root}/COMPLETE.json" | sha256sum -c -
  python - "${VLM_STAGE1_WDS}" <<'PY'
import json
import sys
from pathlib import Path

wds = Path(sys.argv[1])
expected = {f"{index:05d}.tar" for index in range(4000)}
actual = {path.name for path in wds.glob("*.tar")}
if actual != expected or list(wds.glob("*.tar.part")):
    raise SystemExit("formal WDS must contain exactly 00000.tar through 03999.tar and no partials")
info = json.loads((wds / ".nv-meta/.info.json").read_text())
counts = info.get("shard_counts", {})
if set(counts) != expected or set(counts.values()) != {1000} or sum(counts.values()) != 4_000_000:
    raise SystemExit("formal Energon index is not exactly 4,000 shards / 4,000,000 samples")
PY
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
    [[ "${RESTART}" -eq 0 ]] || {
      echo "resume-continue requeue/restart is blocked pending same-job recovery design" >&2
      exit 2
    }
    RUN_DIR="${VISUAL_NEXT_OUTPUT_ROOT}/resume/${CONFIG_NAME}"
    resume_checkpoint="${RUN_DIR}/checkpoint-10"
    validate_checkpoint "${resume_checkpoint}" 10
    [[ ! -e "${RUN_DIR}/checkpoint-20" ]] || {
      echo "refusing resume-continue: checkpoint-20 already exists or is partial" >&2
      exit 2
    }
    transition_claim="${RUN_DIR}/.claim-checkpoint-10-to-20"
    mkdir "${transition_claim}" || {
      echo "refusing duplicate checkpoint-10 to checkpoint-20 transition" >&2
      exit 2
    }
    printf '%s\n' "${SLURM_JOB_ID}" > "${transition_claim}/job-id.txt"
    overrides+=(trainer.max_steps=20 trainer.save_strategy=steps trainer.save_steps=10
      trainer.milestone_save_steps=[] trainer.save_total_limit=null trainer.save_only_model=false
      trainer.resume_from_checkpoint="${resume_checkpoint}" trainer.report_to=none)
    ;;
  formal)
    contains_config "${CONFIG_NAME}" || { echo "unsupported formal config" >&2; exit 2; }
    validate_formal_data
    RUN_DIR="${VISUAL_NEXT_OUTPUT_ROOT}/formal/${CONFIG_NAME}"
    if [[ "${RESTART}" -eq 0 ]]; then
      mkdir -p "$(dirname "${RUN_DIR}")"
      mkdir "${RUN_DIR}" # atomic initial claim for this arm
    else
      [[ -d "${RUN_DIR}" ]] || { echo "formal requeue has no run directory" >&2; exit 2; }
      latest_step="$(find "${RUN_DIR}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-[1-9]*' \
        -printf '%f\n' | sed 's/^checkpoint-//' | sort -n | tail -1)"
      [[ -n "${latest_step}" ]] || { echo "formal requeue has no positive checkpoint" >&2; exit 2; }
      resume_checkpoint="${RUN_DIR}/checkpoint-${latest_step}"
      validate_checkpoint "${resume_checkpoint}" "${latest_step}"
      overrides+=(trainer.resume_from_checkpoint="${resume_checkpoint}")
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
export ATTEMPT_DIR RUN_DIR

# Immutable per-attempt audit: metadata hashes plus tar name/size/mtime identity,
# never a hash of the hundreds of GiB of tar payloads.
git rev-parse HEAD > "${ATTEMPT_DIR}/git-sha.txt"
git status --porcelain=v1 > "${ATTEMPT_DIR}/git-status.txt"
cp uv.lock "${ATTEMPT_DIR}/uv.lock"
cp devtools/visual_next_campaign.slurm "${ATTEMPT_DIR}/launcher.slurm"
if [[ "${CAMPAIGN_MODE}" == formal ]]; then
  data_root="$(dirname "${VLM_STAGE1_WDS}")"
  cp "${data_root}/COMPLETE.json" "${ATTEMPT_DIR}/COMPLETE.json"
  cp "${data_root}/source-manifest.json" "${ATTEMPT_DIR}/source-manifest.json"
  sha256sum "${ATTEMPT_DIR}/COMPLETE.json" "${ATTEMPT_DIR}/source-manifest.json" \
    > "${ATTEMPT_DIR}/formal-data-sha256.txt"
fi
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
printf '%q ' srun --kill-on-bad-exit=1 --ntasks=1 --gpus=h200:2 --cpus-per-task=16 \
  --cpu-bind=cores python -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m vlm -cn "${CONFIG_NAME}" \
  trainer.output_dir="${RUN_DIR}" hydra.run.dir="${RUN_DIR}/hydra-${SLURM_JOB_ID}-${RESTART}" \
  "${overrides[@]}" > "${ATTEMPT_DIR}/command.txt"
printf '\n' >> "${ATTEMPT_DIR}/command.txt"
python -m vlm -cn "${CONFIG_NAME}" --cfg job "${overrides[@]}" \
  > "${ATTEMPT_DIR}/composed-config.yaml"

echo "mode=${CAMPAIGN_MODE} config=${CONFIG_NAME} run=${RUN_DIR} attempt=${ATTEMPT_DIR}"
echo "rdzv=${MASTER_ADDR}:${MASTER_PORT}/${RDZV_ID} data=${VLM_STAGE1_WDS}"
srun --kill-on-bad-exit=1 --ntasks=1 --gpus=h200:2 --cpus-per-task=16 \
  --cpu-bind=cores python -m torch.distributed.run --standalone --nproc_per_node=2 \
  --no_python bash -c '
  set -euo pipefail
  rank="${LOCAL_RANK}"
  cpus="$(python - <<"PY"
import os

rank = int(os.environ["LOCAL_RANK"])
affinity = sorted(os.sched_getaffinity(0))
assert len(affinity) == 16, affinity
print(",".join(map(str, affinity[rank * 8 : (rank + 1) * 8])))
PY
)"
  TARGET_CPUS="${cpus}" python - <<"PY"
import os
import pathlib
import time
import torch

rank = int(os.environ["LOCAL_RANK"])
target_cpus = {int(cpu) for cpu in os.environ["TARGET_CPUS"].split(",")}
os.sched_setaffinity(0, target_cpus)
os.sched_setaffinity(os.getppid(), target_cpus)
affinity = sorted(os.sched_getaffinity(0))
assert len(affinity) == 8, f"rank {rank}: expected 8 CPUs, got {affinity}"
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
assert torch.cuda.device_count() == 2, f"rank {rank}: visible={visible!r} count={torch.cuda.device_count()}"
torch.cuda.set_device(rank)
device = rank
props = torch.cuda.get_device_properties(device)
host = os.uname().nodename
print(f"preflight host={host} rank={rank} cpus={affinity} visible={visible} "
      f"current_device={device} gpu={props.name} uuid={props.uuid}", flush=True)
root = pathlib.Path(os.environ["ATTEMPT_DIR"])
(root / f"affinity-rank{rank}.txt").write_text(",".join(map(str, affinity)))
(root / f"uuid-rank{rank}.txt").write_text(str(props.uuid))
marker = root / "affinity-ok"
if rank == 0:
    affinity_paths = [root / f"affinity-rank{i}.txt" for i in range(2)]
    uuid_paths = [root / f"uuid-rank{i}.txt" for i in range(2)]
    deadline = time.time() + 60
    paths = affinity_paths + uuid_paths
    while not all(path.exists() for path in paths) and time.time() < deadline: time.sleep(0.1)
    assert all(path.exists() for path in paths), "timed out collecting CPU/GPU identities"
    sets = [set(map(int, path.read_text().split(","))) for path in affinity_paths]
    assert all(len(cpus) == 8 for cpus in sets) and len(set().union(*sets)) == 16, sets
    uuids = [path.read_text() for path in uuid_paths]
    assert len(set(uuids)) == 2, f"GPU UUIDs overlap: {uuids}"
    marker.write_text("two disjoint 8-core sets and two unique GPU UUIDs verified\n")
else:
    deadline = time.time() + 60
    while not marker.exists() and time.time() < deadline: time.sleep(0.1)
    assert marker.exists(), "rank 0 did not verify CPU affinities"
PY
  exec python -u -m vlm -cn "${CONFIG_NAME}" trainer.output_dir="${RUN_DIR}" \
    hydra.run.dir="${RUN_DIR}/hydra-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}" "$@"
' _ "${overrides[@]}"
