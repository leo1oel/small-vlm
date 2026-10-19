#!/usr/bin/env python3
"""Finite native preparation/wait; only a verified release permits training."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

EXPERIMENT = "2026-10-14-p1a-e11-factorial-0p6b"
CORE = "d00bb353ea87d21a7df5dd18d16fdb37e5cb2b39"
RUNTIME_CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
LOCK = "47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560"
RUNTIME_SHA = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"

def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""): value.update(block)
    return value.hexdigest()

def read(path): return json.loads(Path(path).read_text())

def write(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())

def main():
    repo = Path(os.environ["REPO"])
    setup = repo / "experiments" / EXPERIMENT / "setup"
    scratch = Path(os.environ["VLM_SCRATCH"])
    arm, seed = os.environ["VLM_CAMPAIGN_ARM"], int(os.environ["VLM_CAMPAIGN_SEED"])
    if arm not in ("n-none", "n-dist", "x-none", "x-dist", "x-sig") or seed not in (42, 43):
        raise ValueError("not one of the approved ten runs")
    attempt = f"{arm}-s{seed}-a01"
    root = scratch / "setup" / EXPERIMENT
    worker = root / attempt / "worker"
    worker.parent.mkdir(parents=True, exist_ok=True); worker.mkdir()
    started = float(os.environ["VLM_NATIVE_STARTED_EPOCH"]); deadline = started + 86400
    phase_wait_seconds = min(7200, max(1, int(os.environ.get("VLM_PREPARE_WAIT_SECONDS", "7200"))))
    stop_paths = [root / "STOP", worker.parent / "STOP"]
    active = None
    child_exit_code = None
    phase, code, job = "identity", 2, None
    launch_commit = None
    os.environ.update(VLM_SMOKE_DIR=str(worker), VLM_WORKER_DIR=str(worker),
                      VLM_SMOKE_ATTEMPT=attempt, VLM_SMOKE_STARTED_AT=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                      VLM_RUNTIME_ARCHIVE=str(scratch / "runtime/smoke1-54d535b-runtime.tar"),
                      VLM_RUNTIME_SHA256=RUNTIME_SHA)

    def stopped():
        if any(path.exists() for path in stop_paths): raise RuntimeError("STOP requested; no training or retry")
        if time.time() >= deadline - 60: raise TimeoutError("native job deadline reached")

    def wait_for(path):
        wait_deadline = min(deadline - 60, time.time() + phase_wait_seconds)
        while not path.is_file():
            stopped()
            if time.time() >= wait_deadline: raise TimeoutError("prerequisite wait expired: " + path.name)
            time.sleep(10)

    def terminate():
        if active is not None and active.poll() is None:
            try:
                os.killpg(active.pid, signal.SIGTERM)
                active.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL); active.wait(timeout=10)
            except ProcessLookupError: pass

    def interrupted(signum, _):
        terminate(); raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)

    def run(command, log, seconds, extra=None):
        nonlocal active, child_exit_code
        stopped()
        end = min(deadline - 60, time.time() + seconds)
        env = dict(os.environ); env.update(extra or {})
        with (worker / log).open("x") as output:
            active = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env,
                                      cwd=repo, start_new_session=True)
            try:
                while active.poll() is None:
                    stopped()
                    if time.time() >= end: raise TimeoutError("phase deadline reached: " + log)
                    time.sleep(5)
                child_exit_code = active.returncode
                if active.returncode: raise RuntimeError(f"phase failed: {log}, exit={active.returncode}")
            finally: terminate()
        active = None

    def freeze():
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, timeout=20).strip()
        if launch_commit and head != launch_commit: raise RuntimeError("launch checkout HEAD changed")
        excludes = [".", ":!experiments", ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"]
        for rev in (CORE, "HEAD"):
            subprocess.run(["git", "-C", str(repo), "diff", "--exit-code", "--quiet", rev, "--", *excludes], check=True, timeout=30)
        other = subprocess.check_output(["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "--", *excludes], text=True, timeout=20)
        if other.strip() or sha(repo / "uv.lock") != LOCK: raise RuntimeError("unexpected core files or runtime lock mismatch")
        return head

    try:
        receipt_path = worker.parent / "submission.json"
        end = time.time() + 60
        while not receipt_path.is_file() and time.time() < end: stopped(); time.sleep(2)
        receipt = read(receipt_path); job = str(receipt.get("job_id", ""))
        manifest = setup / "manifests" / f"{attempt}.yaml"
        if (not re.fullmatch(r"[0-9a-f]{16}", job) or receipt.get("attempt") != attempt
                or receipt.get("manifest_sha256") != sha(manifest)):
            raise RuntimeError("actual native submission receipt mismatch")
        launch_commit = freeze()
        if receipt.get("launch_commit") != launch_commit: raise RuntimeError("submission launch_commit mismatch")
        inherited = os.environ.get("VLM_MERLIN_JOB_ID")
        if inherited and inherited != job: raise RuntimeError("inherited native id mismatch")
        # Only alias the real native id for upstream filenames, never an allocation.
        os.environ.update(VLM_JOB_ID=job, VLM_MERLIN_JOB_ID=job, SLURM_JOB_ID=job,
                          VLM_ARM=f"{arm}-s{seed}", VLM_STOP_AT=str(int(deadline - 1800)),
                          VLM_RUNS_ROOT=str(scratch / "runs"), MSC_CACHE_DIR=str(worker / "msc-cache"))
        for key in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES", "SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            if os.environ.get(key): raise RuntimeError("unexpected inherited allocation/rank metadata: " + key)
        if socket.gethostname().split(".")[0] in ("n124-174-050", "n124-173-212"):
            raise RuntimeError("known faulty worker host")
        source_hashes = {name: sha(setup / name) for name in
                         ("merlin_campaign.sh", "native_campaign.py", "runtime_stage.py", "stage_local_dataset.py", "worker_precheck.py")}
        profile_sha = sha(repo / "devtools/clusters/merlin.sh")
        write(worker / "start.json", {"schema": "small-vlm-merlin-pr50/v1", "job_id": job,
              "scheduler": "merlin/arnold", "attempt": attempt, "arm": arm, "seed": seed,
              "native_ids": {key: os.environ.get(key) for key in ("ARNOLD_ID", "ARNOLD_TRIAL_ID", "ARNOLD_WORKER_NUM", "ARNOLD_WORKER_GPU")},
              "approved_core": CORE, "runtime_core": RUNTIME_CORE, "runtime_sha256": RUNTIME_SHA,
              "launch_commit": launch_commit, "source_sha256": source_hashes, "profile_sha256": profile_sha, "host": socket.gethostname(),
              "started_epoch": started, "deadline_epoch": deadline, "stop_at_epoch": int(deadline - 1800),
              "phase_limits_seconds": {"verified_corpus_wait": phase_wait_seconds, "local_data_stage": 7200,
                                       "release_wait": phase_wait_seconds}, "shape": {"nodes": 1, "gpus": 4, "cpus": 32, "memory_mib": 512000},
              "training": {"steps": 22667, "gradient_accumulation": 2, "tokens_per_rank": 8000},
              "no_auto_retry": True})
        phase = "runtime"
        run(["/usr/bin/python3", str(setup / "runtime_stage.py"), "stage"], "runtime-stage.log", 900,
            {"VLM_APPROVED_COMMIT": RUNTIME_CORE})
        phase = "hardware"
        run([str(Path(os.environ["VLM_VENV"]) / "bin/python"), str(setup / "worker_precheck.py"), "hardware"], "hardware.log", 120)
        phase = "waiting_for_verified_corpus"
        wait_for(Path(os.environ["VLM_DATA_RECEIPT"]))
        phase = "local_data_stage"
        run(["/usr/bin/python3", str(setup / "stage_local_dataset.py"), "stage"], "data-stage.log",
            7200)
        phase = "waiting_for_release"
        gate_path = root / "release-gate.json"
        wait_for(gate_path)
        gate = read(gate_path)
        expected = {"schema": "small-vlm-merlin-pr50-release/v1", "status": "passed", "experiment": EXPERIMENT,
                    "approved_core": CORE, "launch_commit": launch_commit, "runtime_sha256": RUNTIME_SHA,
                    "data_receipt_sha256": sha(os.environ["VLM_DATA_RECEIPT"])}
        if any(gate.get(key) != value for key, value in expected.items()): raise RuntimeError("release gate identity mismatch")
        for name in ("smoke1", "smoke2", "hardware", "approval_sync"):
            check = gate.get("checks", {}).get(name, {})
            if check.get("status") != "passed" or not check.get("evidence"): raise RuntimeError("release check missing: " + name)
            for item in check["evidence"]:
                evidence = Path(item["path"])
                if not evidence.is_absolute() or sha(evidence) != item["sha256"]: raise RuntimeError("release evidence changed: " + name)
        frozen_spec = (repo / "experiments" / EXPERIMENT / "README.md").read_text()
        recorded = re.search(r"^commit: *([0-9a-f]{40}) *$", frozen_spec, re.MULTILINE)
        if not recorded or gate["checks"]["approval_sync"].get("recorded_commit") != recorded[1]:
            raise RuntimeError("release approval does not match the frozen spec")
        freeze()
        if any(sha(setup / name) != value for name, value in source_hashes.items()): raise RuntimeError("prepared helper changed while waiting")
        if sha(repo / "devtools/clusters/merlin.sh") != profile_sha or sha(manifest) != receipt["manifest_sha256"]:
            raise RuntimeError("profile or submitted manifest changed while waiting")
        phase = "verify_local_data"
        run(["/usr/bin/python3", str(setup / "stage_local_dataset.py"), "verify"], "data-verify.log", 300)
        write(worker / "release-gate.json", {"status": "passed", "gate_sha256": sha(gate_path), "checks": gate["checks"]})
        phase = "inputs"
        run(["/usr/bin/python3", str(setup / "worker_precheck.py"), "inputs"], "inputs.log", 600)
        phase = "training"
        out = scratch / "runs" / EXPERIMENT / arm / "0.6b" / f"s{seed}" / "cosine"
        if out.exists(): raise RuntimeError("existing campaign output; no automatic resume or overwrite")
        if time.time() >= deadline - 1800: raise TimeoutError("insufficient time before checkpoint stop deadline")
        run(["bash", str(setup / "merlin_campaign.sh"), "--train"], "training.log", deadline - time.time() - 60)
        checkpoint = out / "checkpoint-22667"
        state, marker = read(checkpoint / "trainer_state.json"), read(checkpoint / "checkpoint_complete.json")
        if state.get("global_step") != 22667 or marker.get("global_step") != 22667 or marker.get("world_size") != 4:
            raise RuntimeError("full campaign has not completed all 22667 updates on four ranks")
        phase, code = "completed", 0
    except BaseException as error:
        code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 2
        # Exception strings from training/auth are intentionally not printed.
        print("native-campaign-failed: " + type(error).__name__ + " phase=" + phase, flush=True)
    finally:
        terminate()
        result = {"schema": "small-vlm-merlin-pr50/v1", "scheduler": "merlin/arnold", "job_id": job,
                  "attempt": attempt, "arm": arm, "seed": seed, "status": "completed" if code == 0 else "failed",
                  "exit_code": code, "child_exit_code": child_exit_code, "phase": phase, "launch_commit": launch_commit, "approved_core": CORE,
                  "ended_epoch": time.time(), "artifact_sha256": {p.name: sha(p) for p in worker.iterdir() if p.is_file()}}
        write(worker / "completion.json", result)
        print("native-campaign-receipt: " + json.dumps(result, sort_keys=True), flush=True)
    return code

if __name__ == "__main__": sys.exit(main())
