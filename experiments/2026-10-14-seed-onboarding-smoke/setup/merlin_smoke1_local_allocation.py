#!/usr/bin/env python3
"""One native allocation; early precheck receipt, externally approved continuation."""

import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

PREFIX = "experiments/2026-10-14-seed-onboarding-smoke/setup"
CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
ATTEMPT = "smoke1-local-allocation-a02"
SCRATCH = Path(os.environ["VLM_SCRATCH"])
REPO = Path(os.environ["REPO"])
ROOT = SCRATCH / "setup" / ATTEMPT
WORKER = ROOT / "worker"
SUBMISSION = ROOT / "submission.json"
PRECHECK = SCRATCH / "setup/train-precheck-local-a02/worker/completion.json"
TRAIN = SCRATCH / "setup/smoke1-train-local-a02/worker/completion.json"
GATE = SCRATCH / "setup/smoke1-train-local-a02/prelaunch-gate.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    with (WORKER / name).open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def wait_file(path, seconds, label):
    end = time.monotonic() + seconds
    last = 0
    while not path.is_file():
        if time.monotonic() >= end:
            raise TimeoutError(label + " wait expired; allocation will exit")
        if time.monotonic() - last >= 60:
            print(
                f"allocation: waiting for {label}; remaining_s={int(end - time.monotonic())}",
                flush=True,
            )
            last = time.monotonic()
        time.sleep(min(10, max(0, end - time.monotonic())))


def child(checkout, attempt, script):
    env = dict(os.environ)
    env.update(
        REPO=str(checkout),
        VLM_SMOKE_ATTEMPT=attempt,
        VLM_SMOKE_DIR=str(SCRATCH / "setup" / attempt / "worker"),
        VLM_SUBMISSION_RECEIPT=str(SUBMISSION),
        VLM_ALLOCATION_ATTEMPT=ATTEMPT,
        VLM_ALLOCATION_REPO=str(REPO),
        VLM_TRAIN_PRECHECK_COMPLETION=str(PRECHECK),
        VLM_PRELAUNCH_GATE=str(GATE),
    )
    # No checkpoint reuse, auto-retry, or artificial work while waiting.
    proc = subprocess.Popen(
        ["bash", str(checkout / PREFIX / script)], env=env, start_new_session=True
    )
    try:
        code = proc.wait(timeout=10800)
    except BaseException:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=35)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        raise
    if code:
        raise RuntimeError(f"{attempt} exited {code}; no automatic retry")


def completion(path, schema, job):
    value = json.loads(path.read_text())
    if (
        value.get("schema") != schema
        or value.get("status") != "passed"
        or value.get("exit_code") != 0
        or value.get("job_id") != job
        or value.get("approved_commit") != CORE
    ):
        raise RuntimeError("child completion did not pass with this allocation identity")
    return value


def fault_check():
    host = socket.gethostname()
    ips = subprocess.check_output(["hostname", "-I"], text=True).split()
    bad_hosts = {"n124-174-050", "n124-173-212"}
    bad_ips = {"10.124.174.50", "10.124.173.212"}
    args = ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible and visible != "all":
        args += ["--id=" + visible]
    assigned = subprocess.check_output(args, text=True).split()
    bad_gpus = {
        "GPU-f20547d1-ef13-fcbb-6672-d8c0b52c3818",
        "GPU-6ed5f78c-48c5-22ee-f058-5a66bc1ba898",
    }
    evidence = {
        "host": host,
        "ips": ips,
        "assigned_gpu_uuids": assigned,
        "rejected": host.split(".")[0] in bad_hosts
        or bool(set(ips) & bad_ips)
        or bool(set(assigned) & bad_gpus),
    }
    save("hardware-guard.json", evidence)
    if evidence["rejected"]:
        raise RuntimeError("known-fault host/IP or assigned GPU UUID; refusing without reset")


def main():
    WORKER.mkdir(parents=True, exist_ok=False)
    code, job = 1, None
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        wait_file(SUBMISSION, 60, "native submission receipt")
        receipt = json.loads(SUBMISSION.read_text())
        job = receipt.get("job_id", "")
        if (
            not re.fullmatch("[0-9a-f]{16}", job)
            or receipt.get("attempt") != ATTEMPT
            or receipt.get("manifest_sha256")
            != sha(REPO / PREFIX / "merlin-smoke1-local-allocation.yaml")
        ):
            raise RuntimeError("native submission identity or allocation manifest mismatch")
        os.environ.update(VLM_JOB_ID=job, VLM_MERLIN_JOB_ID=job)
        save(
            "start.json",
            {
                "schema": "small-vlm-merlin-smoke1-allocation/v1",
                "scheduler": "merlin/arnold",
                "job_id": job,
                "attempt": ATTEMPT,
                "approved_commit": CORE,
                "started_at_utc": started,
                "checkout_commit": subprocess.check_output(
                    ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
                ).strip(),
                "source_sha256": {
                    str(p.relative_to(REPO)): sha(p)
                    for p in sorted((REPO / PREFIX).iterdir())
                    if p.is_file()
                },
                "deadlines_seconds": {
                    "data_wait": 7200,
                    "runtime_stage": 900,
                    "data_stage": 7200,
                    "precheck_training": 1800,
                    "continuation_wait": 7200,
                    "full_training": 1800,
                },
            },
        )
        fault_check()
        wait_file(Path(os.environ["VLM_DATA_RECEIPT"]), 7200, "verified NAS dataset completion")
        child(REPO, "train-precheck-local-a02", "merlin_train_precheck.sh")
        completion(PRECHECK, "small-vlm-merlin-train-precheck/v1", job)
        save(
            "precheck-ready.json",
            {
                "status": "ready_for_external_eval",
                "job_id": job,
                "completion_path": str(PRECHECK),
                "completion_sha256": sha(PRECHECK),
            },
        )
        print(
            "allocation: original four-step precheck passed; completion published; awaiting external four-image eval/judge and approval",
            flush=True,
        )
        directive_path = ROOT / "continue.json"
        wait_file(directive_path, 7200, "hash-bound continuation directive")
        directive = json.loads(directive_path.read_text())
        expected = {
            "schema": "small-vlm-merlin-smoke1-continuation/v1",
            "status": "approved",
            "job_id": job,
            "approved_commit": CORE,
            "runtime_sha256": os.environ["VLM_RUNTIME_SHA256"],
            "train_precheck_completion_sha256": sha(PRECHECK),
            "prelaunch_gate_sha256": sha(GATE),
        }
        if any(directive.get(k) != v for k, v in expected.items()):
            raise RuntimeError(
                "continuation directive does not bind the actual precheck/runtime/approval gate"
            )
        checkout = Path(directive["training_checkout"])
        if (
            checkout == REPO
            or not checkout.is_absolute()
            or checkout.parent != REPO.parent
            or not checkout.name.startswith("small-vlm-launch-")
        ):
            raise RuntimeError("continuation requires a separate frozen launch checkout")
        commit = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        if (
            not re.fullmatch("[0-9a-f]{40}", str(directive.get("training_commit", "")))
            or directive["training_commit"] != commit
        ):
            raise RuntimeError("continuation checkout commit mismatch")
        if subprocess.check_output(
            ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=all"],
            text=True,
        ).strip():
            raise RuntimeError("continuation checkout is not immutable/clean")
        if directive.get("training_wrapper_sha256") != sha(
            checkout / PREFIX / "merlin_smoke1_train.sh"
        ):
            raise RuntimeError("continuation training wrapper hash mismatch")
        save(
            "accepted-continuation.json",
            {**directive, "status": "accepted", "directive_sha256": sha(directive_path)},
        )
        child(checkout, "smoke1-train-local-a02", "merlin_smoke1_train.sh")
        completion(TRAIN, "small-vlm-merlin-smoke1-train/v1", job)
        code = 0
    except Exception as error:
        # Only infrastructure/validation labels are emitted; no credential operations occur here.
        print("allocation: failed: " + str(error), file=sys.stderr, flush=True)
    finally:
        save(
            "completion.json",
            {
                "schema": "small-vlm-merlin-smoke1-allocation/v1",
                "scheduler": "merlin/arnold",
                "job_id": job,
                "attempt": ATTEMPT,
                "approved_commit": CORE,
                "status": "passed" if code == 0 else "failed",
                "exit_code": code,
                "started_at_utc": started,
                "ended_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "artifact_sha256": {p.name: sha(p) for p in WORKER.iterdir() if p.is_file()},
            },
        )
    return code


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    raise SystemExit(main())
