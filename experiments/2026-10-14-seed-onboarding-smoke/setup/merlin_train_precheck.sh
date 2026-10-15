#!/usr/bin/env bash
# Native Merlin preparation: no submission, installation, resume or retry.
set -euo pipefail
umask 077

export REPO=${REPO:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-train-precheck-a01}
export VLM_CLUSTER=${VLM_CLUSTER:-merlin} VLM_RUNNER=${VLM_RUNNER:-seed}
export VLM_SCRATCH=${VLM_SCRATCH:-/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed}
export VLM_RUNTIME_ROOT=${VLM_RUNTIME_ROOT:-/tmp/small-vlm-seed-runtime}
export VLM_VENV=${VLM_VENV:-$VLM_RUNTIME_ROOT/venvs/small-vlm}
export VLM_SMOKE_ATTEMPT=${VLM_SMOKE_ATTEMPT:-train-precheck-a01}
export VLM_SUBMISSION_RECEIPT=${VLM_SUBMISSION_RECEIPT:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/submission.json}
export VLM_GPU_COMPLETION=${VLM_GPU_COMPLETION:-$VLM_SCRATCH/setup/gpu-smoke-a01/worker/completion.json}
export VLM_LOADER_COMPLETION=${VLM_LOADER_COMPLETION:-$VLM_SCRATCH/setup/loader-a01/worker/completion.json}
export VLM_SMOKE_DIR=${VLM_SMOKE_DIR:-$VLM_SCRATCH/setup/$VLM_SMOKE_ATTEMPT/worker}
export VLM_APPROVED_COMMIT=54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1
export VLM_OP_TOKEN_FILE=${VLM_OP_TOKEN_FILE:-$VLM_SCRATCH/private/runners-token}
export VLM_OP=${VLM_OP:-$VLM_SCRATCH/runtime/op-2.41.0}
export VLM_RECAP_WDS=${VLM_RECAP_WDS:-yiming/encoder-recap-clean-v1}
export VLM_EXPERIMENT=2026-10-14-seed-onboarding-smoke VLM_ARM=control-smoke
export VLM_WANDB_MODE=online WANDB_MODE=online
export NPROC=4 RESUME=0 AUTO_REQUEUE=0
SETUP=$REPO/experiments/$VLM_EXPERIMENT/setup
HELPER=$SETUP/gpu_compute_smoke.py

# All receipt operations are CPU-only; authenticated errors are sanitized below.
cpu_record() {
  python3 - "$@" <<'PY'
import hashlib, importlib.util, json, math, os, re, socket, stat, sys, time
from pathlib import Path
from urllib.request import urlopen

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
def loader_measurement():
    path = Path(os.environ["VLM_LOADER_COMPLETION"])
    completion_bytes = path.read_bytes()
    prior = json.loads(completion_bytes)
    if (prior.get("schema") != "small-vlm-merlin-loader-benchmark/v1"
            or prior.get("scheduler") != "merlin/arnold"
            or prior.get("status") != "measured" or prior.get("exit_code") != 0
            or not re.fullmatch(r"[0-9a-f]{16}", str(prior.get("job_id", "")))
            or prior.get("approved_commit") != os.environ["VLM_APPROVED_COMMIT"]
            or prior.get("paths", {}).get("VLM_RUNTIME_SHA256") != os.environ["VLM_RUNTIME_SHA256"]):
        raise RuntimeError("preceding loader benchmark did not complete on the approved core/runtime")
    expected_benchmark = {"ranks": 1, "world_size": 4, "duration": 600, "warmup": 240,
                          "interval": 30,
                          "config": "exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full"}
    if prior.get("benchmark") != expected_benchmark:
        raise RuntimeError("preceding loader benchmark config or measurement shape mismatch")
    sources = ["uv.lock", "devtools/benchmark_data_loader.slurm", "devtools/benchmark_data_loader.py",
               "devtools/cluster_env.sh", "devtools/secrets.sh", "devtools/clusters/merlin.sh",
               "src/vlm/data/msc_config_wds.yaml"]
    sources += [str((setup / name).relative_to(repo)) for name in
                ("merlin-loader-benchmark.yaml", "merlin_loader_benchmark.sh",
                 "loader_benchmark_receipt.py", "gpu_compute_smoke.py")]
    for name in sources:
        if prior.get("source_sha256", {}).get(name) != digest(repo / name):
            raise RuntimeError("preceding loader source hash mismatch: " + name)
    result_bytes = (path.parent / "benchmark-result.json").read_bytes()
    result_sha = hashlib.sha256(result_bytes).hexdigest()
    if prior.get("artifact_sha256", {}).get("benchmark-result.json") != result_sha:
        raise RuntimeError("preceding loader result hash mismatch")
    result = json.loads(result_bytes)
    expected_configuration = {"ranks": 1, "world_size": 4, "num_workers_per_rank": 8,
                              "wds_path": "yiming/encoder-recap-clean-v1"}
    if (result.get("status") != "measured" or result.get("launcher_exit_code") != 0
            or result.get("validation_errors") != [] or result.get("all_rank_exit_codes") != [0]
            or result.get("configuration") != expected_configuration):
        raise RuntimeError("preceding loader result is incomplete or has the wrong rank/data shape")
    steady = result.get("steady_state")
    rate = steady.get("samples_per_s") if isinstance(steady, dict) else None
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise RuntimeError("preceding loader result lacks finite positive steady samples/s")
    return {"status": "measured", "job_id": prior["job_id"],
            "completion_path": str(path), "completion_sha256": hashlib.sha256(completion_bytes).hexdigest(),
            "result_sha256": result_sha, "benchmark": expected_benchmark,
            "steady_state": steady, "overall": result.get("overall"),
            "scope": "Prior one-rank loader measurement; root reviews adequacy before submission. No throughput approval threshold."}
def identity():
    receipt = json.loads(Path(os.environ["VLM_SUBMISSION_RECEIPT"]).read_text())
    job = str(receipt.get("job_id", ""))
    if not re.fullmatch(r"[0-9a-f]{16}", job):
        raise RuntimeError("receipt needs an actual 16-hex Merlin job_id")
    if receipt.get("attempt") != os.environ["VLM_SMOKE_ATTEMPT"]:
        raise RuntimeError("submission attempt mismatch")
    if receipt.get("manifest_sha256") != digest(setup / "merlin-train-precheck.yaml"):
        raise RuntimeError("submitted manifest hash mismatch")
    if os.environ.get("VLM_MERLIN_JOB_ID", job) != job:
        raise RuntimeError("inherited Merlin id differs from submission receipt")
    return job
def base():
    sources = ["uv.lock", "devtools/train_precision_control.slurm",
               "devtools/train_precision_control.py", "devtools/clusters/merlin.sh"]
    sources += [str(path.relative_to(repo)) for path in sorted(setup.iterdir()) if path.is_file()]
    return {
        "schema": "small-vlm-merlin-train-precheck/v1",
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
        "deadlines_seconds": {"runtime_staging": 900, "execution": 2400, "outer": 2700},
        "training": {"launcher": "devtools/train_precision_control.slurm",
                     "arguments": ["control", "fp32", "smoke"], "nproc": 4,
                     "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
                     "schedule_horizon": 22667, "stop_after_updates": 4},
        "paths": {key: os.environ.get(key) for key in
                  ("REPO", "VLM_VENV", "VLM_RUNTIME_ARCHIVE", "VLM_RUNTIME_SHA256",
                   "VLM_SUBMISSION_RECEIPT", "VLM_GPU_COMPLETION", "VLM_LOADER_COMPLETION", "VLM_SMOKE_DIR",
                   "PRECISION_CONTROL_ROOT", "VLM_HF_HOME", "VLM_CHECKPOINTS", "VLM_DATASETS")},
        "source_sha256": {name: digest(repo / name) for name in sources},
        "data_source": os.environ["VLM_RECAP_WDS"],
        "cache_policy": {"line_size": "8M", "location": os.environ.get("MSC_CACHE_DIR")},
        "wandb_mode": os.environ["VLM_WANDB_MODE"],
        "auto_retry": False,
    }
if mode == "job-id":
    print(identity())
elif mode == "gate":
    path = Path(os.environ["VLM_GPU_COMPLETION"])
    prior = json.loads(path.read_text())
    if prior.get("schema") != "small-vlm-merlin-gpu-smoke/v1" or prior.get("status") != "passed" or prior.get("exit_code") != 0:
        raise RuntimeError("preceding GPU compatibility completion did not pass")
    if not re.fullmatch(r"[0-9a-f]{16}", str(prior.get("job_id", ""))):
        raise RuntimeError("preceding GPU completion lacks its actual Merlin id")
    if prior.get("approved_commit") != os.environ["VLM_APPROVED_COMMIT"]:
        raise RuntimeError("preceding GPU check used a different approved commit")
    if prior.get("paths", {}).get("VLM_RUNTIME_SHA256") != os.environ.get("VLM_RUNTIME_SHA256"):
        raise RuntimeError("preceding GPU check used a different runtime archive")
    compute = path.parent / "compute.json"
    if prior.get("artifact_sha256", {}).get("compute.json") != digest(compute):
        raise RuntimeError("preceding compute result hash mismatch")
    if json.loads(compute.read_text()).get("status") != "passed":
        raise RuntimeError("preceding CUDA computation did not pass")
    write("compatibility-gate.json", {"status": "passed", "job_id": prior["job_id"],
                                     "completion_sha256": digest(path)})
    write("loader-gate.json", loader_measurement())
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
    if os.environ["VLM_RECAP_WDS"] != "yiming/encoder-recap-clean-v1":
        raise RuntimeError("this precheck is prepared for the approved Azure stream")
    sas = os.environ.get("AZURE_SAS_TOKEN", "").strip().strip("\"'")
    if "?" not in sas:
        raise RuntimeError("streaming credential not available")
    endpoint, query = sas.split("?", 1)
    url = endpoint.rstrip("/") + "/data/yiming/encoder-recap-clean-v1/manifests/pipeline-state.json?" + query
    try:
        with urlopen(url, timeout=45) as response:
            payload = response.read((1 << 20) + 1)
    except Exception as error:
        # Exception text may contain the SAS URL: never print or persist it.
        raise RuntimeError("stream manifest request failed: " + type(error).__name__) from None
    manifest_hash = hashlib.sha256(payload).hexdigest()
    if manifest_hash != assets.RECAP_STATE_SHA256:
        raise RuntimeError("stream manifest pinned SHA256 mismatch")
    write("inputs.json", {"status": "ready", "hf_models": models,
                          "stage1_sha256": checkpoint_hashes, "stream_manifest_sha256": manifest_hash,
                          "stream_source": os.environ["VLM_RECAP_WDS"], "cache_line_size": "8M",
                          "loader_measurement": json.loads((worker / "loader-gate.json").read_text())})
elif mode == "checkpoint":
    checkpoint = Path(os.environ["PRECISION_CONTROL_ROOT"]) / "control/fp32/smoke/checkpoint-4"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state.get("global_step") != 4:
        raise RuntimeError("original four-step smoke did not produce global_step 4")
    write("training-result.json", {"status": "completed", "global_step": 4,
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
        raise RuntimeError("passing receipt requires the four-step training result")
    write("completion.json", result)
    print("merlin-train-precheck-receipt: " + json.dumps(result, sort_keys=True), flush=True)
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
  export VLM_CUDA_HOME=${VLM_CUDA_HOME:-$(python3 "$HELPER" runtime-path cuda_home)}
  export VLM_CUDA_COMPAT_DIR=${VLM_CUDA_COMPAT_DIR:-$(python3 "$HELPER" runtime-path cuda_compat_dir)}
  export CUDA_HOME=$VLM_CUDA_HOME CUDA_PATH=$VLM_CUDA_HOME
  export PATH=$VLM_RUNTIME_ROOT/bin:$VLM_CUDA_HOME/bin:$VLM_VENV/bin:$PATH
  export LD_LIBRARY_PATH=$VLM_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PYTHONPATH=$REPO/src:$REPO/devtools
  export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export VLM_WANDB_MODE=online WANDB_MODE=online
  export TORCH_EXTENSIONS_DIR=$VLM_SMOKE_DIR/torch-extensions TRITON_CACHE_DIR=$VLM_SMOKE_DIR/triton-cache
  export TMPDIR=$VLM_SMOKE_DIR/tmp
  mkdir -p "$TMPDIR"
  [[ -x "$VLM_RUNTIME_ROOT/bin/uv" ]]
  [[ -x $VLM_CUDA_HOME/bin/nvcc && -r $VLM_CUDA_COMPAT_DIR/libcuda.so.1 ]]
  "$VLM_CUDA_HOME/bin/nvcc" --version
  source "$REPO/devtools/cluster_env.sh"
  [[ "$PRECISION_CONTROL_ROOT" == "$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-smoke" ]]
  cpu_record credential-file
  vlm_load_secrets AZURE_SAS_TOKEN WANDB_API_KEY
  cpu_record inputs
  "$VLM_VENV/bin/python" - <<'PY'
import json, os
from pathlib import Path
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
    raise RuntimeError("training precheck requires exactly four CUDA-visible devices")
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
  bash "$REPO/devtools/train_precision_control.slurm" control fp32 smoke
  cpu_record checkpoint
  exit 0
fi

[[ $# == 0 ]] || { echo 'usage: merlin_train_precheck.sh [--run]' >&2; exit 2; }
[[ $VLM_SMOKE_ATTEMPT =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'invalid attempt name' >&2; exit 2; }
source "$REPO/devtools/clusters/merlin.sh"
export VLM_HF_HOME VLM_CHECKPOINTS VLM_DATASETS VLM_RUNS_ROOT
export PRECISION_CONTROL_ROOT=$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-smoke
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
cpu_record start
mkdir -p "$VLM_RUNS_ROOT"
mkdir "$PRECISION_CONTROL_ROOT"
set +e
# Forty minutes includes runtime staging, input checks and original torchrun.
# The manifest's forty-five-minute outer limit leaves CPU receipt-writing time.
timeout --signal=TERM --kill-after=20s 2400s bash "$0" --run \
  2>&1 | tee "$VLM_SMOKE_DIR/train-precheck.log"
statuses=("${PIPESTATUS[@]}")
set -e
status=${statuses[0]}
((status != 0 || statuses[1] == 0)) || status=${statuses[1]}
exit "$status"
