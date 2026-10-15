#!/usr/bin/env bash
# Native Merlin preparation: no submission, installation, resume or retry.
set -euo pipefail
umask 077

export REPO=${REPO:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke1-train-local-a02}
export VLM_CLUSTER=${VLM_CLUSTER:-merlin} VLM_RUNNER=${VLM_RUNNER:-seed}
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_RUNTIME_ROOT=${VLM_RUNTIME_ROOT:-/tmp/small-vlm-seed-runtime}
export VLM_VENV=${VLM_VENV:-$VLM_RUNTIME_ROOT/venvs/small-vlm}
export VLM_SMOKE_ATTEMPT=${VLM_SMOKE_ATTEMPT:-smoke1-train-local-a02}
export VLM_SUBMISSION_RECEIPT=${VLM_SUBMISSION_RECEIPT:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/submission.json}
export VLM_TRAIN_PRECHECK_COMPLETION=${VLM_TRAIN_PRECHECK_COMPLETION:-$VLM_SCRATCH/setup/train-precheck-local-a02/worker/completion.json}
export VLM_NAS_RECAP=${VLM_NAS_RECAP:-$VLM_SCRATCH/datasets/encoder-recap-clean-v1}
export VLM_DATA_RECEIPT=${VLM_DATA_RECEIPT:-$VLM_NAS_RECAP/download-completion.json}
export VLM_FOUR_IMAGE_EVAL_COMPLETION=${VLM_FOUR_IMAGE_EVAL_COMPLETION:-$VLM_SCRATCH/setup/four-image-eval-a02/worker/completion.json}
export VLM_FOUR_IMAGE_JUDGE_COMPLETION=${VLM_FOUR_IMAGE_JUDGE_COMPLETION:-$VLM_SCRATCH/setup/four-image-judge-a02/worker/completion.json}
export VLM_PRELAUNCH_GATE=${VLM_PRELAUNCH_GATE:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/prelaunch-gate.json}
export VLM_SMOKE_DIR=${VLM_SMOKE_DIR:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/worker}
export VLM_APPROVED_COMMIT=54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1
export VLM_OP_TOKEN_FILE=${VLM_OP_TOKEN_FILE:-$VLM_SCRATCH/private/runners-token}
export VLM_OP=${VLM_OP:-$VLM_SCRATCH/runtime/op-2.41.0}
export VLM_RECAP_WDS=${VLM_RECAP_WDS:-/tmp/small-vlm-seed-data/encoder-recap-clean-v1}
export VLM_EXPERIMENT=2026-10-14-seed-onboarding-smoke VLM_ARM=control
export VLM_WANDB_MODE=online WANDB_MODE=online
export NPROC=4 RESUME=0 AUTO_REQUEUE=0 VLM_SEGMENT_STEPS=300
SETUP=$REPO/experiments/$VLM_EXPERIMENT/setup
HELPER=$SETUP/gpu_compute_smoke.py

# All receipt operations are CPU-only; authenticated errors are sanitized below.
cpu_record() {
  python3 - "$@" <<'PY'
import hashlib, importlib.util, json, os, re, socket, stat, sys, time
from pathlib import Path

mode = sys.argv[1]
repo = Path(os.environ["REPO"])
worker = Path(os.environ["VLM_SMOKE_DIR"])
setup = repo / "experiments/2026-10-14-seed-onboarding-smoke/setup"
def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(8 << 20), b""):
            value.update(part)
    return value.hexdigest()
def write(name, value):
    with (worker / name).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
def completion(path, schema, status="passed"):
    value = json.loads(path.read_text())
    if (value.get("schema") != schema or value.get("status") != status or value.get("exit_code") != 0
            or value.get("scheduler") != "merlin/arnold"
            or not re.fullmatch(r"[0-9a-f]{16}", str(value.get("job_id", "")))
            or value.get("approved_commit") != os.environ["VLM_APPROVED_COMMIT"]
            or value.get("paths", {}).get("VLM_RUNTIME_SHA256") != os.environ["VLM_RUNTIME_SHA256"]):
        raise RuntimeError("preceding completion did not pass with the approved core/runtime: " + schema)
    return value
def artifact(prior, parent, name):
    path = parent / name
    if prior.get("artifact_sha256", {}).get(name) != digest(path):
        raise RuntimeError("preceding artifact hash mismatch: " + name)
    return json.loads(path.read_text())
def sources_match(prior, names):
    for name in names:
        if prior.get("source_sha256", {}).get(name) != digest(repo / name):
            raise RuntimeError("preceding source hash mismatch: " + name)
def identity():
    receipt = json.loads(Path(os.environ["VLM_SUBMISSION_RECEIPT"]).read_text())
    job = str(receipt.get("job_id", ""))
    if not re.fullmatch(r"[0-9a-f]{16}", job):
        raise RuntimeError("receipt needs an actual 16-hex Merlin job_id")
    allocation = os.environ.get("VLM_ALLOCATION_REPO")
    expected_attempt = os.environ["VLM_ALLOCATION_ATTEMPT"] if allocation else os.environ["VLM_SMOKE_ATTEMPT"]
    manifest = Path(allocation) / "experiments/2026-10-14-seed-onboarding-smoke/setup/merlin-smoke1-local-allocation.yaml" if allocation else setup / "merlin-smoke1-train.yaml"
    if receipt.get("attempt") != expected_attempt or receipt.get("manifest_sha256") != digest(manifest):
        raise RuntimeError("actual native submission attempt/manifest mismatch")
    if os.environ.get("VLM_MERLIN_JOB_ID", job) != job:
        raise RuntimeError("inherited Merlin id differs from submission receipt")
    return job
def base():
    sources = ["uv.lock", "devtools/train_precision_control.slurm",
               "devtools/train_precision_control.py", "devtools/clusters/merlin.sh"]
    sources += [str(path.relative_to(repo)) for path in sorted(setup.iterdir()) if path.is_file()]
    return {
        "schema": "small-vlm-merlin-smoke1-train/v1",
        "scheduler": "merlin/arnold", "job_id": os.environ.get("VLM_JOB_ID"),
        "native_ids": {key: os.environ.get(key) for key in
                       ("ARNOLD_ID", "ARNOLD_TRIAL_ID", "ARNOLD_WORKER_NUM")},
        "launcher_job_id_mapping": {
            "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
            "source": "actual Merlin submission.json job_id; filename compatibility only",
            "scheduler_is_slurm": False,
        },
        "attempt": os.environ["VLM_SMOKE_ATTEMPT"],
        "host": socket.gethostname(), "runner": os.environ["VLM_RUNNER"],
        "cluster": os.environ["VLM_CLUSTER"],
        "approved_commit": os.environ["VLM_APPROVED_COMMIT"],
        "started_at_utc": os.environ["VLM_SMOKE_STARTED_AT"],
        "requested_resources": {"nodes": 1, "gpus": 4, "cpus": 32, "memory_mib": 512000},
        "deadlines_seconds": {"runtime_staging": 900, "data_staging": 7200, "original_training": 1800, "execution": 10200, "outer": 10800},
        "training": {"launcher": "devtools/train_precision_control.slurm",
                     "arguments": ["control", "fp32", "full"], "nproc": 4,
                     "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
                     "schedule_horizon": 22667, "stop_after_updates": 300},
        "paths": {key: os.environ.get(key) for key in
                  ("REPO", "VLM_VENV", "VLM_RUNTIME_ARCHIVE", "VLM_RUNTIME_SHA256",
                   "VLM_SUBMISSION_RECEIPT", "VLM_TRAIN_PRECHECK_COMPLETION",
                   "VLM_NAS_RECAP", "VLM_DATA_RECEIPT", "VLM_FOUR_IMAGE_EVAL_COMPLETION", "VLM_FOUR_IMAGE_JUDGE_COMPLETION",
                   "VLM_PRELAUNCH_GATE", "VLM_SMOKE_DIR",
                   "PRECISION_CONTROL_ROOT", "VLM_HF_HOME", "VLM_CHECKPOINTS", "VLM_DATASETS",
                   "VLM_LOCAL_JOB_ROOT", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR",
                   "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME", "TMPDIR")},
        "source_sha256": {name: digest(repo / name) for name in sources},
        "data_source": os.environ["VLM_RECAP_WDS"],
        "data_route": "nas-to-node-local",
        "allocation_attempt": os.environ.get("VLM_ALLOCATION_ATTEMPT"),
        "wandb_mode": os.environ["VLM_WANDB_MODE"],
        "auto_retry": False,
    }
if mode == "job-id":
    print(identity())
elif mode == "gate":
    path = Path(os.environ["VLM_TRAIN_PRECHECK_COMPLETION"])
    prior = completion(path, "small-vlm-merlin-train-precheck/v1")
    training = prior.get("training", {})
    expected_training = {"launcher": "devtools/train_precision_control.slurm",
                         "arguments": ["control", "fp32", "smoke"], "nproc": 4,
                         "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
                         "schedule_horizon": 22667, "stop_after_updates": 4}
    if training != expected_training:
        raise RuntimeError("preceding training was not the original four-rank/four-step precheck")
    prefix = "experiments/2026-10-14-seed-onboarding-smoke/setup/"
    sources_match(prior, ["uv.lock", "devtools/train_precision_control.slurm",
                         "devtools/train_precision_control.py", "devtools/clusters/merlin.sh"]
                  + [prefix + name for name in ("merlin-train-precheck.yaml", "merlin_train_precheck.sh", "gpu_compute_smoke.py", "stage_local_dataset.py")])
    result = artifact(prior, path.parent, "training-result.json")
    if result.get("status") != "completed" or result.get("global_step") != 4:
        raise RuntimeError("preceding training did not complete global_step 4")
    local_data = artifact(prior, path.parent, "data-stage.json")
    artifact(prior, path.parent, "data-files.json")
    if (local_data.get("status") != "verified" or local_data.get("file_count") != 2116
            or local_data.get("destination") != os.environ["VLM_RECAP_WDS"]
            or local_data.get("download_completion_sha256") != digest(os.environ["VLM_DATA_RECEIPT"])
            or local_data.get("data_files_sha256") != digest(path.parent / "data-files.json")):
        raise RuntimeError("four-step precheck did not use this complete verified local corpus")
    native_checks = {"data_choice": (path, prior, "data-stage.json")}
    eval_root = Path(os.environ["VLM_RUNS_ROOT"]) / "2026-10-14-seed-onboarding-smoke-smoke-a02/eval"
    for kind in ("eval", "judge"):
        item_path = Path(os.environ[f"VLM_FOUR_IMAGE_{kind.upper()}_COMPLETION"])
        item = completion(item_path, f"small-vlm-merlin-four-image-{kind}/v1")
        sources_match(item, ["uv.lock", "devtools/eval_precision_control.slurm", "devtools/eval_capeval_judge.slurm",
                             "devtools/paper_heldout_score.py", "devtools/eval_capeval_caption.py", "devtools/eval_capeval_judge.py",
                             "devtools/cluster_env.sh", "devtools/secrets.sh", "devtools/clusters/merlin.sh"]
                      + [prefix + name for name in (f"merlin-four-image-{kind}.yaml", "merlin_four_image.sh",
                                                    "four_image_receipt.py", "gpu_compute_smoke.py")])
        output = artifact(item, item_path.parent, "result.json")
        predecessor = artifact(item, item_path.parent, "prior-gate.json")
        output_dir = eval_root if kind == "eval" else eval_root / "judge"
        if (item.get("kind") != kind or item.get("limit") != 4 or item.get("checkpoint") != result["checkpoint"]
                or output.get("status") != "passed" or output.get("kind") != kind or output.get("limit") != 4
                or output.get("checkpoint") != result["checkpoint"] or output.get("output_dir") != str(output_dir)
                or predecessor.get("status") != "passed" or predecessor.get("training_job_id") != prior["job_id"]
                or predecessor.get("training_completion_sha256") != digest(path)):
            raise RuntimeError("four-image result does not cover this checkpoint-4 precheck: " + kind)
        if kind == "eval" and (output.get("coco_rows") != 4 or output.get("caption_count") != 4):
            raise RuntimeError("evaluation lacks four COCO rows and four captions")
        if kind == "judge" and (output.get("judged_images") != 4 or output.get("checklist_items", 0) <= 0
                or predecessor.get("eval_job_id") != native_checks["four_image_eval"][1]["job_id"]
                or predecessor.get("eval_completion_sha256") != digest(native_checks["four_image_eval"][0])):
            raise RuntimeError("judge did not finish the same four-image evaluation")
        if not output.get("output_sha256"):
            raise RuntimeError("four-image output hashes are missing: " + kind)
        for name, expected_hash in output["output_sha256"].items():
            if Path(name).name != name or digest(output_dir / name) != expected_hash:
                raise RuntimeError("four-image output changed after completion: " + kind)
        native_checks["four_image_" + kind] = (item_path, item, "result.json")
    gate_path = Path(os.environ["VLM_PRELAUNCH_GATE"])
    gate = json.loads(gate_path.read_text())
    if gate.get("schema") != "small-vlm-merlin-smoke1-prelaunch/v1" or gate.get("status") != "passed":
        raise RuntimeError("root has not verified the complete prelaunch loop")
    expected = {"approved_commit": os.environ["VLM_APPROVED_COMMIT"],
                "runtime_sha256": os.environ["VLM_RUNTIME_SHA256"],
                "train_completion_sha256": digest(path)}
    if any(gate.get(key) != value for key, value in expected.items()):
        raise RuntimeError("prelaunch gate core/runtime/training identity mismatch")
    checks = gate.get("checks", {})
    for name in ("data_choice", "four_image_eval", "four_image_judge", "approval_sync"):
        check = checks.get(name, {})
        if check.get("status") != "passed" or not check.get("evidence"):
            raise RuntimeError("prelaunch check missing reviewed evidence: " + name)
        for artifact in check["evidence"]:
            evidence = Path(artifact["path"])
            if not evidence.is_absolute() or digest(evidence) != artifact["sha256"]:
                raise RuntimeError("prelaunch evidence hash mismatch: " + name)
        if name != "approval_sync" and not check.get("launch_id"):
            raise RuntimeError("prelaunch evidence needs its actual launch id: " + name)
        if name in native_checks:
            completion_path, completed, result_name = native_checks[name]
            evidence = {item["path"]: item["sha256"] for item in check["evidence"]}
            if (check["launch_id"] != completed["job_id"]
                    or evidence.get(str(completion_path)) != digest(completion_path)
                    or evidence.get(str(completion_path.parent / result_name)) != digest(completion_path.parent / result_name)):
                raise RuntimeError("root review must bind the actual native completion and result: " + name)
    choice = checks["data_choice"]
    if (choice.get("route") != "nas-to-node-local" or choice.get("source") != os.environ["VLM_NAS_RECAP"]
            or choice.get("destination") != os.environ["VLM_RECAP_WDS"]
            or choice.get("download_completion_sha256") != digest(os.environ["VLM_DATA_RECEIPT"])):
        raise RuntimeError("data choice must bind the verified NAS-to-local corpus")
    for name in ("four_image_eval", "four_image_judge"):
        if checks[name].get("limit") != 4 or checks[name].get("checkpoint") != result["checkpoint"]:
            raise RuntimeError("prelaunch evaluation/judge must cover the four-image checkpoint-4 loop")
    spec_text = (repo / "experiments/2026-10-14-seed-onboarding-smoke/README.md").read_text()
    recorded = re.search(r"^commit: *([0-9a-f]{40}) *$", spec_text, re.MULTILINE)
    if not recorded or checks["approval_sync"].get("recorded_commit") != recorded[1]:
        raise RuntimeError("approval sync must record the approved head in the frozen spec")
    write("prelaunch-gate.json", {"status": "passed", "train_job_id": prior["job_id"],
                                 "train_completion_sha256": digest(path),
                                 "reviewed_gate_sha256": digest(gate_path),
                                 "local_dataset": local_data,
                                 "checks": checks})
elif mode == "start":
    write("start.json", base())
elif mode == "credential-file":
    token = Path(os.environ["VLM_OP_TOKEN_FILE"])
    if token.resolve().is_relative_to(repo.resolve()) or stat.S_IMODE(token.stat().st_mode) != 0o600:
        raise RuntimeError("runner token must be outside checkout with mode 600")
    if not os.access(os.environ["VLM_OP"], os.X_OK):
        raise RuntimeError("public op executable has not been provisioned")
elif mode == "inputs":
    scratch = Path(os.environ["VLM_SCRATCH"]).resolve()
    for key in ("VLM_HF_HOME", "VLM_CHECKPOINTS", "VLM_DATASETS", "VLM_RUNS_ROOT"):
        if not Path(os.environ[key]).resolve().is_relative_to(scratch):
            raise RuntimeError(f"{key} must remain under the dedicated NAS profile root")
    # Only the original downloader's stdlib module is imported to reuse asset hashes.
    spec = importlib.util.spec_from_file_location("asset_contract", repo / "devtools/fetch_azure_assets.py")
    assets = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(assets)
    checkpoint = Path(os.environ["VLM_CHECKPOINTS"]) / assets.ARM_E
    checkpoint_hashes = {}
    for name, expected in assets.CHECKPOINTS[assets.ARM_E].items():
        actual = digest(checkpoint / name)
        if actual != expected:
            raise RuntimeError(f"Stage-1 checkpoint hash mismatch: {name}")
        checkpoint_hashes[name] = actual
    models = {}
    for model, revision in (
        ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
        ("google/siglip2-so400m-patch16-naflex", "cc24074f717b612951c2dead130904ab9b65a81e"),
    ):
        cache = Path(os.environ["VLM_HF_HOME"]) / "hub" / ("models--" + model.replace("/", "--"))
        if (cache / "refs/main").read_text().strip() != revision:
            raise RuntimeError(f"runbook model revision is not cached as refs/main: {model}")
        snapshot = cache / "snapshots" / revision
        required = ["config.json"]
        required += ["tokenizer.json", "tokenizer_config.json"] if model.startswith("Qwen/") else ["preprocessor_config.json"]
        index = snapshot / "model.safetensors.index.json"
        required += sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else ["model.safetensors"]
        for name in required:
            if not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0:
                raise RuntimeError(f"missing cached model input: {model}/{name}")
        models[model] = {"revision": revision, "required_files": len(required)}
    local = Path(os.environ["VLM_RECAP_WDS"])
    manifest_hash = digest(local / "manifests/pipeline-state.json")
    staged = json.loads((worker / "data-stage.json").read_text())
    if (manifest_hash != assets.RECAP_STATE_SHA256 or staged.get("status") != "verified"
            or staged.get("destination") != str(local)
            or staged.get("download_completion_sha256") != digest(os.environ["VLM_DATA_RECEIPT"])
            or staged.get("data_files_sha256") != digest(worker / "data-files.json")):
        raise RuntimeError("local dataset has not completed verified staging")
    write("inputs.json", {"status": "ready", "hf_models": models,
                          "stage1_sha256": checkpoint_hashes, "pipeline_state_sha256": manifest_hash,
                          "data_source": str(local), "data_route": "nas-to-node-local",
                          "data_stage_sha256": digest(worker / "data-stage.json")})
elif mode == "checkpoint":
    checkpoint = Path(os.environ["PRECISION_CONTROL_ROOT"]) / "control/fp32/full/checkpoint-300"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state.get("global_step") != 300:
        raise RuntimeError("original segmented full run did not produce global_step 300")
    marker = json.loads((checkpoint / "checkpoint_complete.json").read_text())
    if marker.get("global_step") != 300 or marker.get("world_size") != 4:
        raise RuntimeError("checkpoint-300 did not finish all four ranks")
    if not (checkpoint.parent / "checkpoint-0").is_dir():
        raise RuntimeError("the original step-zero milestone is missing")
    write("training-result.json", {"status": "completed", "global_step": 300,
                                   "checkpoint": str(checkpoint),
                                   "loss_history": [{"step": row.get("step"), "loss": row["loss"]}
                                                    for row in state.get("log_history", []) if "loss" in row]})
elif mode == "receipt":
    code = int(sys.argv[2])
    result = base()
    result.update(exit_code=code, status="passed" if code == 0 else "failed",
                  ended_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  artifact_sha256={path.name: digest(path) for path in worker.iterdir() if path.is_file()})
    if code == 0 and not (worker / "training-result.json").is_file():
        raise RuntimeError("passing receipt requires the 300-step training result")
    write("completion.json", result)
    print("merlin-smoke1-train-receipt: " + json.dumps(result, sort_keys=True), flush=True)
else:
    raise ValueError("unknown recorder mode")
PY
}

if [[ ${1:-} == --run ]]; then
  cd "$REPO"
  git diff --quiet "$VLM_APPROVED_COMMIT" HEAD -- . ':!experiments' \
    ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
  git diff --quiet HEAD -- . ':!experiments' \
    ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md'
  unexpected=$(git ls-files --others --exclude-standard -- . ':!experiments' \
    ':!devtools/clusters/merlin.sh' ':!docs/clusters/merlin.md')
  [[ -z "$unexpected" ]] || { echo 'untracked core files: refusing launch' >&2; exit 2; }
  cpu_record gate
  timeout --signal=TERM --kill-after=20s 900s python3 "$HELPER" stage
  timeout --signal=TERM --kill-after=20s 7200s python3 "$SETUP/stage_local_dataset.py" stage
  export VLM_CUDA_HOME=${VLM_CUDA_HOME:-$(python3 "$HELPER" runtime-path cuda_home)}
  export VLM_CUDA_COMPAT_DIR=${VLM_CUDA_COMPAT_DIR:-$(python3 "$HELPER" runtime-path cuda_compat_dir)}
  export CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
  export PATH=$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$VLM_VENV/bin:$PATH
  export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PYTHONPATH=$REPO/src:$REPO/devtools
  export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export VLM_WANDB_MODE=online WANDB_MODE=online
  [[ -x "$VLM_RUNTIME_ROOT/bin/uv" ]]
  [[ -x $VLM_CUDA_HOME/bin/nvcc && -r $VLM_CUDA_COMPAT_DIR/libcuda.so.1 ]]
  "$VLM_CUDA_HOME/bin/nvcc" --version
  source "$REPO/devtools/cluster_env.sh"
  [[ "$PRECISION_CONTROL_ROOT" == "$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-a02" ]]
  cpu_record credential-file
  vlm_load_secrets WANDB_API_KEY
  cpu_record inputs
  "$VLM_VENV/bin/python" - <<'PY'
import json, os
from pathlib import Path
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
    raise RuntimeError("Smoke 1 training requires exactly four CUDA-visible devices")
info = {"cuda_available": True, "visible_devices": 4, "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "devices": [{"index": i, "name": torch.cuda.get_device_name(i),
                     "uuid": str(getattr(torch.cuda.get_device_properties(i), "uuid", ""))}
                    for i in range(4)]}
with (Path(os.environ["VLM_SMOKE_DIR"]) / "cuda.json").open("x") as handle:
    json.dump(info, handle, indent=2)
print("training-cuda-check: " + json.dumps(info), flush=True)
PY
  echo "native-scheduler: merlin job=$VLM_JOB_ID; SLURM_JOB_ID aliases that actual id only for upstream filenames"
  timeout --signal=TERM --kill-after=30s 1800s bash "$REPO/devtools/train_precision_control.slurm" control fp32 full
  cpu_record checkpoint
  exit 0
fi

[[ $# == 0 ]] || { echo 'usage: merlin_smoke1_train.sh [--run]' >&2; exit 2; }
[[ $VLM_SMOKE_ATTEMPT =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'invalid attempt name' >&2; exit 2; }
source "$REPO/devtools/clusters/merlin.sh"
export VLM_HF_HOME VLM_CHECKPOINTS VLM_DATASETS VLM_RUNS_ROOT
export PRECISION_CONTROL_ROOT=$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-a02
mkdir -p "$(dirname "$VLM_SMOKE_DIR")"
mkdir "$VLM_SMOKE_DIR"
export VLM_SMOKE_STARTED_AT
VLM_SMOKE_STARTED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
finish() {
  local status=$?
  trap - EXIT TERM INT
  cpu_record receipt "$status" || echo 'receipt-write failed; absence is not success; inspect native logs' >&2
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for ((i=0; i<30; i++)); do
  [[ -f "$VLM_SUBMISSION_RECEIPT" ]] && break
  sleep 1
done
export VLM_JOB_ID VLM_MERLIN_JOB_ID SLURM_JOB_ID
VLM_JOB_ID=$(cpu_record job-id)
VLM_MERLIN_JOB_ID=$VLM_JOB_ID
SLURM_JOB_ID=$VLM_JOB_ID
# The legacy variable is only an alias of the actual native receipt ID.
# No Slurm allocation, node, rank or restart metadata is synthesized.
export MSC_CACHE_DIR=$VLM_SCRATCH/msc-cache/job-$VLM_JOB_ID
# Keep compiled libraries and temporary files off NAS, isolated by actual job and attempt.
export VLM_LOCAL_JOB_ROOT=/tmp/small-vlm-seed-jobs/$VLM_JOB_ID/$VLM_SMOKE_ATTEMPT
export TORCH_EXTENSIONS_DIR=$VLM_LOCAL_JOB_ROOT/torch-extensions
export TRITON_CACHE_DIR=$VLM_LOCAL_JOB_ROOT/triton-cache
export TORCHINDUCTOR_CACHE_DIR=$VLM_LOCAL_JOB_ROOT/inductor-cache
export XDG_CACHE_HOME=$VLM_LOCAL_JOB_ROOT/cache
export TMPDIR=$VLM_LOCAL_JOB_ROOT/tmp
export TMP=$TMPDIR TEMP=$TMPDIR
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
cpu_record start
mkdir -p "$VLM_RUNS_ROOT"
mkdir "$PRECISION_CONTROL_ROOT"
export VLM_LOG_DIR=$PRECISION_CONTROL_ROOT/logs
mkdir "$VLM_LOG_DIR"
set +e
# Data staging and original training have separate bounded deadlines.
timeout --signal=TERM --kill-after=20s 10200s bash "$0" --run \
  2>&1 | tee "$VLM_SMOKE_DIR/smoke1-train.log" "$VLM_LOG_DIR/precision-control-$VLM_JOB_ID.out"
statuses=("${PIPESTATUS[@]}")
set -e
status=${statuses[0]}
((status != 0 || statuses[1] == 0)) || status=${statuses[1]}
exit "$status"
