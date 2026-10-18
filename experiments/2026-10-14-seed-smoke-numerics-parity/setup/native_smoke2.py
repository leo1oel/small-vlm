#!/usr/bin/env python3
"""Smoke 2: actual native identity, verified local inputs, original replay/band check."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

EXPERIMENT = "2026-10-14-seed-smoke-numerics-parity"
CORE = "96acd24f5f3a0c6f599b05359d83a2d842eb29e3"
RUNTIME_CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
RUNTIME_SHA = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
LOCK = "47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560"
MODES = {"precheck": ("smoke2-precheck-a01", "replay-smoke", 4, 1, 1800),
         "replay": ("smoke2-local-a01", "replay", 300, 4, 2700)}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as target:
        json.dump(value, target, indent=2, sort_keys=True)
        target.write("\n")
        target.flush()
        os.fsync(target.fileno())


def main():
    repo = Path(os.environ["REPO"])
    scratch = Path(os.environ["VLM_SCRATCH"])
    setup = repo / "experiments" / EXPERIMENT / "setup"
    mode = os.environ["VLM_SMOKE2_MODE"]
    attempt, run_name, steps, gpus, train_seconds = MODES[mode]
    root = scratch / "setup" / attempt
    worker = root / "worker"
    worker.mkdir(parents=True, exist_ok=False)
    started = time.time()
    deadline = float(os.environ["VLM_ALLOCATION_STARTED_EPOCH"]) + 14400
    os.environ.update(VLM_WORKER_DIR=str(worker), VLM_SMOKE_DIR=str(worker),
                      VLM_SMOKE_ATTEMPT=attempt, VLM_APPROVED_COMMIT=CORE,
                      VLM_EXPECTED_GPUS=str(gpus), VLM_ARM=run_name,
                      VLM_STOP_AT=str(int(deadline - 300)))
    job, head, phase, code, child_exit = None, None, "identity", 2, None
    error_class, subprocess_returncode, timeout_seconds = None, None, None
    active = None
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))

    def stopped():
        if (root / "STOP").exists() or (scratch / "setup/STOP").exists():
            raise RuntimeError("STOP requested")
        if time.time() >= deadline - 60:
            raise TimeoutError("allocation deadline")

    def terminate():
        nonlocal active
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait(timeout=10)
        active = None

    def run(args, log, seconds, overrides=None, allowed=(0,)):
        nonlocal active, child_exit, subprocess_returncode, timeout_seconds
        stopped()
        phase_started = time.time()
        end = min(phase_started + seconds, deadline - 60)
        env = os.environ.copy()
        env.update(overrides or {})
        with (worker / log).open("x") as output:
            active = subprocess.Popen(args, cwd=repo, env=env, stdout=output,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while active.poll() is None:
                    stopped()
                    if time.time() >= end:
                        timeout_seconds = end - phase_started
                        raise TimeoutError("phase deadline: " + log)
                    time.sleep(2)
                child_exit = active.returncode
                if child_exit not in allowed:
                    subprocess_returncode = child_exit
                    raise RuntimeError("phase failed: " + log)
            finally:
                terminate()
        return child_exit

    def freeze():
        nonlocal phase
        previous_phase = phase
        phase = "git_head"
        current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=20).strip()
        if head is not None and current != head:
            raise RuntimeError("launch HEAD changed")
        excludes = [".", ":!experiments", ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"]
        phase = "git_core"
        subprocess.run(["git", "diff", "--exit-code", "--quiet", CORE, "HEAD", "--", *excludes],
                       cwd=repo, timeout=30, check=True)
        phase = "git_clean"
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo, text=True, timeout=30).strip():
            raise RuntimeError("launch checkout must be clean and frozen")
        phase = "runtime_lock"
        if sha(repo / "uv.lock") != LOCK or os.environ["VLM_RUNTIME_SHA256"] != RUNTIME_SHA:
            raise RuntimeError("runtime lock/archive mismatch")
        phase = previous_phase
        return current

    def checkpoint(name, steps):
        path = Path(os.environ["VLM_RUNS_ROOT"]) / "throughput-benchmarks" / f"{name}-{job}" / "out" / f"checkpoint-{steps}"
        state, marker = read(path / "trainer_state.json"), read(path / "checkpoint_complete.json")
        if state.get("global_step") != steps or marker != {"global_step": steps, "world_size": gpus}:
            raise RuntimeError("checkpoint is not complete on all requested ranks")
        rows = {int(row["step"]): row for row in state["log_history"] if "loss" in row}
        if any(step not in rows for step in range(1, steps + 1)):
            raise RuntimeError("training loss/gradient samples missing")
        if any(not math.isfinite(float(row[key])) for row in rows.values() for key in ("loss", "grad_norm")):
            raise RuntimeError("nonfinite training trace")
        if steps == 300 and float(rows[1]["loss"]) > 12.3:
            raise RuntimeError("step-1 loss exceeds the approved limit")
        result = {"status": "completed", "checkpoint": str(path), "global_step": steps,
                  "world_size": gpus, "trainer_state_sha256": sha(path / "trainer_state.json"),
                  "checkpoint_complete_sha256": sha(path / "checkpoint_complete.json"),
                  "step1_loss": rows[1]["loss"]}
        write(worker / f"{name}-result.json", result)
        return path

    try:
        receipt_path = root / "submission.json"
        until = time.time() + 60
        while not receipt_path.is_file() and time.time() < until:
            stopped()
            time.sleep(2)
        receipt = read(receipt_path)
        job = str(receipt.get("job_id", ""))
        if (not re.fullmatch(r"[0-9a-f]{16}", job) or receipt.get("attempt") != attempt
                or receipt.get("manifest_sha256") != sha(setup / f"merlin-smoke2-{mode}.yaml")):
            raise RuntimeError("actual native submission receipt mismatch")
        head = freeze()
        if receipt.get("launch_commit") != head or os.environ.get("VLM_MERLIN_JOB_ID", job) != job:
            raise RuntimeError("actual submission id/commit mismatch")
        os.environ.update(VLM_JOB_ID=job, VLM_MERLIN_JOB_ID=job, SLURM_JOB_ID=job,
                          MSC_CACHE_DIR=str(worker / "msc-cache"))
        # The unchanged throughput launcher overrides Triton/Inductor cache paths.
        # Isolate its run root per attempt and point only its cache directory at local disk.
        run_root = scratch / "runs" / EXPERIMENT / attempt
        local_root = Path("/tmp/small-vlm-seed-jobs") / job / attempt
        cache_paths = {}
        for key, child in (("TMPDIR", "tmp"), ("TORCH_EXTENSIONS_DIR", "torch-extensions"),
                           ("TRITON_CACHE_DIR", "benchmark-cache/triton"),
                           ("TORCHINDUCTOR_CACHE_DIR", "benchmark-cache/inductor"),
                           ("XDG_CACHE_HOME", "xdg")):
            directory = local_root / child
            directory.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(directory)
            cache_paths[key] = str(directory)
        os.environ.update(VLM_RUNS_ROOT=str(run_root), TMP=os.environ["TMPDIR"], TEMP=os.environ["TMPDIR"])
        for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "SLURM_JOB_NUM_NODES", "SLURM_GPUS_ON_NODE"):
            if os.environ.get(key):
                raise RuntimeError("unexpected inherited rank/allocation metadata: " + key)
        sources = {str(path.relative_to(repo)): sha(path) for path in sorted(setup.iterdir()) if path.is_file()}
        for name in ("uv.lock", "devtools/benchmark_training_throughput.slurm", "devtools/benchmark_training_throughput.py",
                     "devtools/train_precision_control.py", "devtools/clusters/merlin.sh",
                     f"experiments/{EXPERIMENT}/compare_band.py", f"experiments/{EXPERIMENT}/tillicum-300-step-reference.csv"):
            sources[name] = sha(repo / name)
        write(worker / "start.json", {"schema": "small-vlm-merlin-smoke2/v1", "job_id": job,
              "scheduler": "merlin/arnold", "approved_commit": CORE, "launch_commit": head,
              "runtime_core": RUNTIME_CORE, "runtime_sha256": RUNTIME_SHA, "source_sha256": sources,
              "started_epoch": started, "deadline_epoch": deadline, "host": socket.gethostname(),
              "attempt": attempt, "mode": mode, "run_root": str(run_root), "local_cache_paths": cache_paths,
              "shape": {"nodes": 1, "gpus": gpus, "cpus": 8 * gpus, "memory_mib": 65536 if gpus == 1 else 512000},
              "training": {"gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
                           "schedule_horizon": 22667, "steps": steps},
              "deviation": "H100; CUDA13 forward compatibility; native scheduler"})
        phase = "prior_gate"
        gate_path = root / "prelaunch-gate.json"
        gate = read(gate_path)
        expected = {"schema": "small-vlm-merlin-smoke2-prelaunch/v1", "status": "passed", "approved_commit": CORE,
                    "launch_commit": head, "runtime_sha256": RUNTIME_SHA, "mode": mode,
                    "data_receipt_sha256": sha(os.environ["VLM_DATA_RECEIPT"])}
        if any(gate.get(key) != value for key, value in expected.items()):
            raise RuntimeError("root's prelaunch gate is absent or mismatched")
        smoke_path = Path(gate["smoke1_completion"])
        smoke = read(smoke_path)
        if (not smoke_path.is_absolute() or sha(smoke_path) != gate["smoke1_completion_sha256"]
                or smoke.get("schema") != "small-vlm-merlin-smoke1-train/v1" or smoke.get("status") != "passed"
                or smoke.get("exit_code") != 0 or smoke.get("approved_commit") != RUNTIME_CORE
                or smoke.get("paths", {}).get("VLM_RUNTIME_SHA256") != RUNTIME_SHA
                or not re.fullmatch(r"[0-9a-f]{16}", str(smoke.get("job_id", "")))):
            raise RuntimeError("actual Smoke1 completion has not passed")
        result_path = smoke_path.parent / "training-result.json"
        result = read(result_path)
        if (smoke.get("artifact_sha256", {}).get(result_path.name) != sha(result_path)
                or result.get("status") != "completed" or result.get("global_step") != 300):
            raise RuntimeError("Smoke1 did not complete its approved 300 steps")
        approval = gate.get("approval_sync", {})
        recorded = re.search(r"^commit: *([0-9a-f]{40}) *$", (repo / "experiments" / EXPERIMENT / "README.md").read_text(), re.M)
        if not recorded or approval.get("status") != "passed" or approval.get("recorded_commit") != recorded[1] or not approval.get("evidence"):
            raise RuntimeError("frozen spec approval is missing")
        for item in approval["evidence"]:
            if not Path(item["path"]).is_absolute() or sha(item["path"]) != item["sha256"]:
                raise RuntimeError("approval evidence hash mismatch")
        if mode == "replay":
            precheck_path = Path(gate["precheck_completion"])
            prior = read(precheck_path)
            if (not precheck_path.is_absolute() or sha(precheck_path) != gate["precheck_completion_sha256"]
                    or prior.get("schema") != "small-vlm-merlin-smoke2/v1"
                    or prior.get("mode") != "precheck" or prior.get("status") != "passed" or prior.get("exit_code") != 0
                    or prior.get("approved_commit") != CORE or prior.get("runtime_sha256") != RUNTIME_SHA
                    or not re.fullmatch(r"[0-9a-f]{16}", str(prior.get("job_id", "")))):
                raise RuntimeError("the actual one-GPU Smoke2 launch check has not passed")
            for filename in ("start.json", "replay-smoke-result.json", "prelaunch-gate.json"):
                if prior.get("artifact_sha256", {}).get(filename) != sha(precheck_path.parent / filename):
                    raise RuntimeError("Smoke2 launch-check artifact changed")
            precheck_start = read(precheck_path.parent / "start.json")
            precheck_result = read(precheck_path.parent / "replay-smoke-result.json")
            precheck_gate = read(precheck_path.parent / "prelaunch-gate.json")
            if (precheck_start.get("shape", {}).get("gpus") != 1
                    or precheck_result.get("global_step") != 4 or precheck_result.get("world_size") != 1
                    or precheck_gate.get("smoke1_completion_sha256") != gate["smoke1_completion_sha256"]
                    or precheck_gate.get("data_receipt_sha256") != gate["data_receipt_sha256"]
                    or any(precheck_start.get("source_sha256", {}).get(name) != value for name, value in sources.items())):
                raise RuntimeError("Smoke2 launch-check shape, inputs or frozen source mismatch")
        write(worker / "prelaunch-gate.json", {"status": "passed", "gate_sha256": sha(gate_path), "smoke1_job_id": smoke["job_id"], **gate})
        phase = "runtime"
        run(["/usr/bin/python3", str(setup / "runtime_stage.py"), "stage"], "runtime-stage.log", 900,
            {"VLM_APPROVED_COMMIT": RUNTIME_CORE})
        phase = "hardware"
        run([str(Path(os.environ["VLM_VENV"]) / "bin/python"), str(setup / "worker_precheck.py"), "hardware"], "hardware.log", 120)
        phase = "local_data"
        run(["/usr/bin/python3", str(setup / "stage_local_dataset.py"), "stage"], "data-stage.log", 7200)
        phase = "inputs"
        run(["/usr/bin/python3", str(setup / "worker_precheck.py"), "inputs"], "inputs.log", 600)
        freeze()
        if any(sha(repo / name) != value for name, value in sources.items()):
            raise RuntimeError("frozen source changed during preparation")
        phase = run_name
        out = run_root / "throughput-benchmarks" / f"{run_name}-{job}"
        if out.exists():
            raise RuntimeError("existing run directory; no automatic resume/overwrite")
        # Never replace a previous attempt's root/cache. Checkpoints/logs stay on NAS.
        run_root.parent.mkdir(parents=True, exist_ok=True)
        run_root.mkdir()
        bench_root = run_root / "throughput-benchmarks"
        bench_root.mkdir()
        cache_link = bench_root / "cache"
        cache_link.symlink_to(local_root / "benchmark-cache", target_is_directory=True)
        if cache_link.resolve() != (local_root / "benchmark-cache").resolve():
            raise RuntimeError("benchmark cache is not the assigned local directory")
        run(["bash", str(setup / "merlin_smoke2.sh"), "--train", run_name, str(steps)], f"{run_name}.log", train_seconds)
        checkpoint_path = checkpoint(run_name, steps)
        if mode == "replay":
            phase = "band"
            band_exit = run(["/usr/bin/python3", str(repo / "experiments" / EXPERIMENT / "compare_band.py"),
                            str(checkpoint_path / "trainer_state.json"), "--out", str(worker / "band.json")],
                           "band.log", 120, allowed=(0, 1))
            band = read(worker / "band.json")
            if band_exit != 0 or band.get("pass") is not True:
                phase, code = "outside_band", 1
            else:
                phase, code = "completed", 0
        else:
            phase, code = "completed", 0
    except BaseException as error:
        error_class = type(error).__name__
        if isinstance(error, subprocess.CalledProcessError) and isinstance(error.returncode, int):
            subprocess_returncode = error.returncode
        if (isinstance(error, subprocess.TimeoutExpired) and isinstance(error.timeout, (int, float))
                and math.isfinite(error.timeout)):
            timeout_seconds = error.timeout
        code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 2
        print("native-smoke2-failed: " + error_class + " phase=" + phase, flush=True)
    finally:
        terminate()
        value = {"schema": "small-vlm-merlin-smoke2/v1", "scheduler": "merlin/arnold", "job_id": job,
                 "attempt": attempt, "mode": mode, "approved_commit": CORE, "launch_commit": head,
                 "runtime_core": RUNTIME_CORE, "runtime_sha256": RUNTIME_SHA,
                 "status": "passed" if code == 0 else "outside_band" if phase == "outside_band" else "failed",
                 "exit_code": code, "child_exit_code": child_exit, "phase": phase, "ended_epoch": time.time(),
                 "error_class": error_class, "subprocess_returncode": subprocess_returncode,
                 "timeout_seconds": timeout_seconds,
                 "artifact_sha256": {path.name: sha(path) for path in worker.iterdir() if path.is_file()}}
        write(worker / "completion.json", value)
        print("native-smoke2-receipt: " + json.dumps(value, sort_keys=True), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
