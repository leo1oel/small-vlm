#!/usr/bin/env python3
"""Record actual assigned hardware; do not install networking dependencies."""
import ctypes
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import torch


def probe(args):
    try:
        value = subprocess.run(args, capture_output=True, text=True, timeout=20)
        return {"returncode": value.returncode, "stdout": value.stdout[:32768], "stderr": value.stderr[:2048]}
    except subprocess.TimeoutExpired:
        return {"error_class": "TimeoutExpired", "timeout_seconds": 20}


def main():
    worker = Path(os.environ["VLM_SMOKE_DIR"])
    host = socket.gethostname()
    short_host = host.split(".")[0]
    interface = json.loads(subprocess.check_output(["ip", "-4", "-json", "addr", "show", "dev", "eth0"], text=True, timeout=10))
    addresses = sorted({item["local"] for link in interface for item in link.get("addr_info", [])
                        if item.get("family") == "inet" and item.get("scope") == "global"})
    ips = subprocess.check_output(["hostname", "-I"], text=True, timeout=10).split()
    bad_hosts = {"n124-174-050", "n124-173-212"}
    bad_ips = {"10.124.174.50", "10.124.173.212"}
    bad_uuids = {"gpu-f20547d1-ef13-fcbb-6672-d8c0b52c3818", "gpu-6ed5f78c-48c5-22ee-f058-5a66bc1ba898"}
    count = torch.cuda.device_count()
    devices = []
    if short_host not in bad_hosts and not set(ips) & bad_ips and torch.cuda.is_available():
        for index in range(count):
            value = torch.cuda.get_device_properties(index)
            uuid = "gpu-" + str(getattr(value, "uuid", "")).lower().removeprefix("gpu-")
            devices.append({"local_index": index, "name": value.name, "uuid": uuid,
                            "memory_bytes": value.total_memory})
    verbs = {"loadable": False}
    try:
        ctypes.CDLL("libibverbs.so.1")
        verbs["loadable"] = True
    except OSError:
        verbs["error_class"] = "OSError"
    bad = (short_host in bad_hosts or bool(set(ips) & bad_ips) or count != 8 or len(devices) != 8
           or len(addresses) != 1 or any(item["uuid"] in bad_uuids or item["uuid"] == "gpu-"
                                         or "H100" not in item["name"] for item in devices))
    status = "failed" if bad else "ready" if verbs["loadable"] else "blocked_dependency"
    data = {"schema": "small-vlm-merlin-preflight-node/v1", "status": status,
            "job_id": os.environ["VLM_JOB_ID"], "native_node_rank": int(os.environ["ARNOLD_ID"]),
            "host": host, "ipv4_eth0": addresses, "host_ips": ips, "visible_devices": count,
            "devices": devices, "torch": torch.__version__, "cuda": torch.version.cuda,
            "libibverbs": verbs,
            "fabric_devices": sorted(p.name for p in Path("/sys/class/infiniband").glob("*")),
            "gpu_visibility": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")},
            "kernel_driver": probe(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv,noheader"]),
            "nvlink": probe(["nvidia-smi", "nvlink", "--status"]),
            "topology": probe(["nvidia-smi", "topo", "-m"]),
            "local_filesystem": probe(["df", "-h", "/tmp"]),
            "cuda_compat_library": str((Path(os.environ["VLM_CUDA_COMPAT_DIR"]) / "libcuda.so.1").resolve())}
    pending = worker / "hardware.json.partial"
    with pending.open("x") as target:
        json.dump(data, target, indent=2, sort_keys=True)
        target.write("\n")
        target.flush()
        os.fsync(target.fileno())
    os.link(pending, worker / "hardware.json")
    pending.unlink()
    print("hardware-status: " + status, flush=True)
    return 0 if status == "ready" else 3 if status == "blocked_dependency" else 2


if __name__ == "__main__":
    sys.exit(main())
