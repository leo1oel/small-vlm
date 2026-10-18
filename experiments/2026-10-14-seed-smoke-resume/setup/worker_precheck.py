#!/usr/bin/env python3
"""Assigned hardware and pinned public model inputs; no training or downloads."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

worker = Path(os.environ["VLM_WORKER_DIR"])
def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""): digest.update(block)
    return digest.hexdigest()

def save(name, value):
    with (worker / name).open("x") as target:
        json.dump(value, target, indent=2, sort_keys=True); target.write("\n")

if sys.argv[1] == "hardware":
    import torch
    host = socket.gethostname().split(".")[0]
    ips = subprocess.check_output(["hostname", "-I"], text=True, timeout=10).split()
    if host in ("n124-174-050", "n124-173-212") or set(ips) & {"10.124.174.50", "10.124.173.212"}:
        raise RuntimeError("known faulty assigned host/IP; refusing compute")
    expected = int(os.environ["VLM_EXPECTED_GPUS"])
    if expected not in (1, 4) or not torch.cuda.is_available() or torch.cuda.device_count() != expected:
        raise RuntimeError("exactly the requested allocated CUDA-visible devices required")
    devices = [{"index": i, "name": torch.cuda.get_device_name(i),
                "uuid": str(getattr(torch.cuda.get_device_properties(i), "uuid", "")).lower()} for i in range(expected)]
    bad = {"gpu-f20547d1-ef13-fcbb-6672-d8c0b52c3818", "gpu-6ed5f78c-48c5-22ee-f058-5a66bc1ba898"}
    if any("H100" not in item["name"] or not item["uuid"] or "gpu-" + item["uuid"].removeprefix("gpu-") in bad for item in devices):
        raise RuntimeError("missing GPU identity, wrong GPU type or known faulty assigned GPU")
    save("hardware.json", {"status": "passed", "host": host, "ips": ips, "visible_devices": expected,
                           "devices": devices, "torch": torch.__version__, "cuda": torch.version.cuda,
                           "visibility": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")}})
elif sys.argv[1] == "inputs":
    scratch = Path(os.environ["VLM_SCRATCH"])
    repo = Path(os.environ["REPO"])
    spec = importlib.util.spec_from_file_location("assets", repo / "devtools/fetch_azure_assets.py")
    assets = importlib.util.module_from_spec(spec); spec.loader.exec_module(assets)
    arm = os.environ["VLM_ARM"]
    checkpoint_hashes = {}
    if arm in ("resume-check", "straight", "resumed"):
        checkpoint = scratch / "checkpoints" / assets.ARM_E
        for name, expected in assets.CHECKPOINTS[assets.ARM_E].items():
            actual = sha(checkpoint / name)
            if actual != expected: raise RuntimeError("pinned ARM-E input hash mismatch: " + name)
            checkpoint_hashes[name] = actual
    models = {}
    for model, revision in (("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
                            ("google/siglip2-so400m-patch16-naflex", "cc24074f717b612951c2dead130904ab9b65a81e")):
        cache = scratch / "hf/hub" / ("models--" + model.replace("/", "--"))
        if (cache / "refs/main").read_text().strip() != revision: raise RuntimeError("pinned HF revision mismatch")
        snapshot = cache / "snapshots" / revision
        required = ["config.json"] + (["tokenizer.json", "tokenizer_config.json"] if model.startswith("Qwen/") else ["preprocessor_config.json"])
        index = snapshot / "model.safetensors.index.json"
        required += sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else ["model.safetensors"]
        for name in required:
            if not (snapshot / name).is_file() or not (snapshot / name).stat().st_size: raise RuntimeError("missing HF cached input")
        models[model] = {"revision": revision, "required_files": required}
    save("inputs.json", {"status": "verified", "arm": arm, "stage1_sha256": checkpoint_hashes, "hf_models": models})
else:
    raise ValueError("expected hardware or inputs")
