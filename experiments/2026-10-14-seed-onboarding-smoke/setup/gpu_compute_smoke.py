#!/usr/bin/env python3
"""Bounded compute checks and allowlisted, create-only Merlin smoke receipts."""

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time


def command(args, timeout=20):
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return {"exit_code": result.returncode, "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip()}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def setup_dir():
    return Path(os.environ["REPO"]) / "experiments/2026-10-14-seed-onboarding-smoke/setup"


def receipt_id():
    source = Path(os.environ["VLM_SUBMISSION_RECEIPT"])
    if not source.is_file():
        raise RuntimeError("missing_submission_receipt: save the actual Merlin submission result first")
    receipt = json.loads(source.read_text())
    job_id = str(receipt.get("job_id", ""))
    if not re.fullmatch(r"[0-9a-f]{16}", job_id):
        raise RuntimeError("submission receipt needs the actual 16-hex Merlin job_id")
    if receipt.get("attempt") != os.environ["VLM_SMOKE_ATTEMPT"]:
        raise RuntimeError("submission receipt attempt does not match this worker")
    expected = sha256(setup_dir() / "merlin-gpu-smoke.yaml")
    if receipt.get("manifest_sha256") != expected:
        raise RuntimeError("submission receipt manifest_sha256 does not match the staged manifest")
    inherited = os.environ.get("VLM_MERLIN_JOB_ID")
    if inherited and inherited != job_id:
        raise RuntimeError("VLM_MERLIN_JOB_ID disagrees with the actual submission receipt")
    return job_id


def basic_receipt():
    repo = Path(os.environ["REPO"])
    sources = ["devtools/check_gpu.slurm", "uv.lock", "devtools/clusters/merlin.sh"]
    sources += [str(p.relative_to(repo)) for p in sorted(setup_dir().glob("*")) if p.is_file()]
    return {
        "schema": "small-vlm-merlin-gpu-smoke/v1",
        "attempt": os.environ["VLM_SMOKE_ATTEMPT"],
        "scheduler": "merlin/arnold", "job_id": os.environ.get("VLM_JOB_ID") or None,
        # These values are distinct identities, not substitutes for a Merlin job id.
        "native_ids": {key: os.environ.get(key) for key in
                       ("ARNOLD_ID", "ARNOLD_TRIAL_ID", "ARNOLD_WORKER_NUM")},
        "gpu_visibility": {key: os.environ.get(key) for key in
                           ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")},
        "host": socket.gethostname(), "runner": os.environ["VLM_RUNNER"],
        "cluster": os.environ["VLM_CLUSTER"],
        "started_at_utc": os.environ["VLM_SMOKE_STARTED_AT"],
        "approved_commit": os.environ["VLM_APPROVED_COMMIT"],
        "checkout_commit": command(["git", "-C", str(repo), "rev-parse", "HEAD"]),
        "paths": {key: os.environ.get(key) for key in
                  ("REPO", "VLM_VENV", "VLM_CUDA_HOME", "VLM_CUDA_COMPAT_DIR",
                   "VLM_RUNTIME_ROOT", "VLM_RUNTIME_ARCHIVE", "VLM_RUNTIME_SHA256",
                   "VLM_SUBMISSION_RECEIPT", "VLM_SMOKE_DIR")},
        "source_sha256": {name: sha256(repo / name) for name in sources if (repo / name).is_file()},
        "deviation": "H100 instead of H200; CUDA 13 forward-compatibility user libraries on the reported kernel driver; native Merlin scheduler",
        "secrets_required": False,
    }


def runtime_manifest():
    return json.loads((Path(os.environ["VLM_RUNTIME_ROOT"]) / "setup/runtime-manifest.json").read_text())


def validate_runtime():
    manifest = runtime_manifest()
    if manifest.get("approved_commit") != os.environ["VLM_APPROVED_COMMIT"]:
        raise RuntimeError("runtime bundle approved_commit mismatch")
    if manifest.get("uv_lock_sha256") != sha256(Path(os.environ["REPO"]) / "uv.lock"):
        raise RuntimeError("runtime bundle uv.lock mismatch")
    paths = manifest["paths"]
    if paths["venv"] != os.environ["VLM_VENV"]:
        raise RuntimeError("runtime bundle venv path mismatch")
    root = Path(os.environ["VLM_RUNTIME_ROOT"]).resolve()
    for key in ("venv", "python_root", "cuda_home", "cuda_compat_dir"):
        if not Path(paths[key]).resolve().is_relative_to(root):
            raise RuntimeError(f"runtime {key} escapes the fixed local runtime root")
    for key, relative in (("venv", "bin/python"), ("cuda_home", "bin/nvcc"),
                          ("cuda_compat_dir", "libcuda.so.1")):
        if not (Path(paths[key]) / relative).exists():
            raise RuntimeError(f"runtime missing {key}/{relative}")
    for key, env in (("cuda_home", "VLM_CUDA_HOME"), ("cuda_compat_dir", "VLM_CUDA_COMPAT_DIR")):
        if os.environ.get(env) and os.environ[env] != paths[key]:
            raise RuntimeError(f"{env} disagrees with the verified runtime bundle")
    return manifest


def stage():
    source = os.environ.get("VLM_RUNTIME_ARCHIVE", "")
    expected = os.environ.get("VLM_RUNTIME_SHA256", "")
    if not source or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError("missing_runtime_bundle: set VLM_RUNTIME_ARCHIVE and its verified VLM_RUNTIME_SHA256")
    root = Path(os.environ["VLM_RUNTIME_ROOT"])
    if str(root) != "/tmp/small-vlm-seed-runtime":
        raise RuntimeError("this archive preserves absolute interpreter links; use /tmp/small-vlm-seed-runtime")
    ready = root / ".verified-bundle.sha256"
    reused = root.exists()
    if reused:
        if not ready.is_file() or ready.read_text().strip() != expected:
            raise RuntimeError("runtime path already exists without this verified bundle; refusing to overwrite")
    else:
        root.mkdir(mode=0o700)
        cached = root / ".runtime.tar"
        digest = hashlib.sha256()
        with open(source, "rb") as incoming, cached.open("xb") as outgoing:
            for chunk in iter(lambda: incoming.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                outgoing.write(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError("runtime archive SHA256 mismatch")
        with tarfile.open(cached) as archive:
            members = archive.getmembers()
            for member in members:
                target = root / member.name
                if Path(member.name).is_absolute() or not target.resolve().is_relative_to(root):
                    raise RuntimeError("runtime archive member escapes the fixed root")
                if member.isdev() or member.isfifo():
                    raise RuntimeError("runtime archive contains an unsupported special file")
                if member.issym() or member.islnk():
                    link = Path(member.linkname)
                    resolved = link if link.is_absolute() else (target.parent if member.issym() else root) / link
                    if not resolved.resolve().is_relative_to(root):
                        raise RuntimeError("runtime archive link escapes the fixed root")
            if sum(member.size for member in members) > shutil.disk_usage(root).free:
                raise RuntimeError("insufficient worker-local space to extract runtime bundle")
        subprocess.run(["tar", "--extract", "--file", str(cached), "--directory", str(root),
                        "--no-same-owner"], check=True, timeout=240)
        validate_runtime()
        with ready.open("x") as handle:
            handle.write(expected + "\n")
        cached.unlink()
    manifest = validate_runtime()
    result = {"archive": source, "sha256": expected, "reused": reused, "manifest": manifest}
    create_json(Path(os.environ["VLM_SMOKE_DIR"]) / "runtime.json", result)
    print("runtime-stage: " + json.dumps(result, sort_keys=True), flush=True)


def preflight():
    nvcc = command([str(Path(os.environ["VLM_CUDA_HOME"]) / "bin/nvcc"), "--version"])
    if nvcc["exit_code"] or not re.search(r"release 13\.0(?:[,\s]|$)", nvcc["stdout"]):
        raise RuntimeError("VLM_CUDA_HOME must provide the prepared CUDA 13.0 toolkit")
    smi = command(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv,noheader"])
    if smi["exit_code"]:
        raise RuntimeError("nvidia-smi failed")
    rows = smi["stdout"].splitlines()
    if not any("H100" in row for row in rows):
        raise RuntimeError("nvidia-smi telemetry contains no H100")
    probes = {
        "nvcc": nvcc, "nvidia_smi": smi,
        "topology": command(["nvidia-smi", "topo", "-m"]),
        "scratch": command(["df", "-h", os.environ["VLM_SCRATCH"]]),
        "kernel_driver": command(["cat", "/proc/driver/nvidia/version"]),
        "infiniband_devices": sorted(p.name for p in Path("/sys/class/infiniband").glob("*")),
        "compat_libcuda_realpath": str((Path(os.environ["VLM_CUDA_COMPAT_DIR"]) / "libcuda.so.1").resolve()),
        "note": "Telemetry may expose more GPUs than the compute allocation; torch must see exactly one. This smoke does not measure whole-node NVLink or cross-node bandwidth.",
    }
    create_json(Path(os.environ["VLM_SMOKE_DIR"]) / "hardware.json", probes)
    print(json.dumps(probes, sort_keys=True), flush=True)


def compute():
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("the pinned FlashAttention wheel requires CPython 3.13")
    versions = {name: importlib.metadata.version(name) for name in ("torch", "deepspeed", "flash-attn")}
    expected = {"deepspeed": "0.19.7", "flash-attn": "2.8.3+cu130torch2.14"}
    if versions["torch"] not in ("2.14.1", "2.14.1+cu130"):
        raise RuntimeError(f"torch pin mismatch: {versions['torch']}")
    for name, version in expected.items():
        if versions[name] != version:
            raise RuntimeError(f"{name} pin mismatch: {versions[name]}")
    # Import all three: metadata alone does not test extension ABI compatibility.
    import torch
    import deepspeed
    import flash_attn
    from flash_attn import flash_attn_func

    if torch.__version__ != "2.14.1+cu130" or torch.version.cuda != "13.0":
        raise RuntimeError(f"runtime mismatch: torch={torch.__version__}, CUDA={torch.version.cuda}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one visible CUDA device is required")
    properties = torch.cuda.get_device_properties(0)
    device_uuid = str(getattr(properties, "uuid", ""))
    uuid_pattern = r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
    runtime_uuid = re.search(uuid_pattern, device_uuid)
    hardware = json.loads((Path(os.environ["VLM_SMOKE_DIR"]) / "hardware.json").read_text())
    telemetry = list(csv.reader(hardware["nvidia_smi"]["stdout"].splitlines(), skipinitialspace=True))
    matching = [row for row in telemetry if len(row) == 5 and runtime_uuid
                and runtime_uuid.group(1).lower() in row[1].lower()]
    if len(matching) != 1 or "H100" not in matching[0][2]:
        raise RuntimeError("cannot match the sole CUDA compute device UUID to one H100 in nvidia-smi telemetry")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    a = ((torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64) % 17) - 8) / 8
    b = a.flip(0).contiguous()
    metrics = {}
    for label, dtype, atol, rtol in (("fp32", torch.float32, 1e-5, 1e-5),
                                    ("bf16", torch.bfloat16, 0.08, 0.02)):
        left, right = a.to(dtype), b.to(dtype)
        reference = left.float() @ right.float()
        start = time.monotonic()
        actual = (left.cuda() @ right.cuda()).float().cpu()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
        if not torch.isfinite(actual).all().item():
            raise RuntimeError(f"{label} matmul returned nonfinite values")
        metrics[label] = {"max_abs_error": (actual - reference).abs().max().item(),
                          "seconds": time.monotonic() - start, "shape": [64, 64]}
    # This is a kernel execution smoke, not a performance or numerics benchmark.
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 32, 2, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
    torch.cuda.synchronize()
    if out.shape != q.shape or not torch.isfinite(out).all().item():
        raise RuntimeError("FlashAttention kernel produced invalid output")
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1]
        if path.startswith("/") and any(name in path for name in ("libcuda.so", "libnvidia-ptxjitcompiler", "libnvidia-nvvm")):
            mapped.add(path)
    expected_libcuda = (Path(os.environ["VLM_CUDA_COMPAT_DIR"]) / "libcuda.so.1").resolve()
    if not any(Path(path).resolve() == expected_libcuda for path in mapped):
        raise RuntimeError("CUDA computation did not load the requested compatibility libcuda")
    result = {"python": sys.version.split()[0], "versions": versions,
              "runtime_versions": {"torch": torch.__version__, "cuda": torch.version.cuda,
                                   "deepspeed": deepspeed.__version__, "flash_attn": flash_attn.__version__},
              "device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
              "compute_device_uuid": device_uuid, "matching_nvidia_smi_row": matching[0],
              "gpu_visibility": {key: os.environ.get(key) for key in
                                 ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")},
              "matmul": metrics, "flash_attention_kernel": "passed",
              "loaded_driver_libraries": sorted(mapped), "status": "passed"}
    create_json(Path(os.environ["VLM_SMOKE_DIR"]) / "compute.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)
    print("compute-smoke: ok", flush=True)


def main():
    mode = sys.argv[1]
    root = Path(os.environ["VLM_SMOKE_DIR"])
    if mode == "job-id":
        print(receipt_id())
    elif mode == "start":
        create_json(root / "start.json", basic_receipt())
    elif mode == "preflight":
        preflight()
    elif mode == "stage":
        stage()
    elif mode == "runtime-path":
        print(validate_runtime()["paths"][sys.argv[2]])
    elif mode == "compute":
        compute()
    elif mode == "receipt":
        status = int(sys.argv[2])
        receipt = basic_receipt()
        receipt.update(exit_code=status, status="passed" if status == 0 else "failed",
                       ended_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       artifact_sha256={p.name: sha256(p) for p in root.iterdir() if p.is_file()})
        if status == 0 and not (root / "compute.json").is_file():
            raise RuntimeError("cannot record a passing smoke without compute.json")
        create_json(root / "completion.json", receipt)
        print("merlin-gpu-smoke-receipt: " + json.dumps(receipt, sort_keys=True), flush=True)
    else:
        raise ValueError(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
