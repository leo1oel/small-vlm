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
import math

EXPERIMENT = "2026-10-14-p1a-e11-factorial-0p6b"
CORE = "0b42da3877cccc7e6d3770793d2fc101b8dbf217"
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
    pilot = os.environ.get("VLM_CAMPAIGN_PILOT") == "1"
    attempt = "identity-smoke-x-dist-s42-a02" if pilot else f"{arm}-s{seed}-a02"
    if pilot and (arm, seed) != ("x-dist", 42): raise ValueError("pilot identity must be x-dist seed42")
    root = scratch / "setup" / EXPERIMENT / "a02"
    worker = root / attempt / "worker"
    worker.parent.mkdir(parents=True, exist_ok=True); worker.mkdir()
    started = float(os.environ["VLM_NATIVE_STARTED_EPOCH"]); deadline = started + 86400
    phase_wait_seconds = min(7200, max(1, int(os.environ.get("VLM_PREPARE_WAIT_SECONDS", "7200"))))
    stop_paths = [root / "STOP", root.parent / "STOP", scratch / "setup/STOP", worker.parent / "STOP"]
    active = None
    child_exit_code = None
    phase, code, job = "identity", 2, None
    error_class = None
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
        child_exit_code = None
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

    def checked_git(command, seconds, label, legacy=False):
        begin = time.time()
        row = {"label": label, "legacy_read_only_replay": legacy, "command": command,
               "started_epoch": begin, "timeout_seconds": seconds}
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=seconds,
                                    env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
            row.update(exit_code=result.returncode, stdout_nonempty=bool(result.stdout.strip()),
                       stderr_nonempty=bool(result.stderr.strip()))
            if result.returncode: raise RuntimeError("identity git check failed: " + label)
            return result.stdout.strip()
        except BaseException as error:
            row["error_class"] = type(error).__name__
            raise
        finally:
            row["elapsed_seconds"] = time.time() - begin
            with (worker / "identity-trace.jsonl").open("a") as output:
                output.write(json.dumps(row, sort_keys=True) + "\n"); output.flush(); os.fsync(output.fileno())

    def freeze():
        nonlocal phase
        phase = "identity_head"
        head = checked_git(["git", "-C", str(repo), "rev-parse", "HEAD"], 20, "head")
        if launch_commit and head != launch_commit: raise RuntimeError("launch checkout HEAD changed")
        excludes = [".", ":!experiments", ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"]
        for rev, label in ((CORE, "approved_core"), ("HEAD", "working_tree")):
            phase = "identity_" + label
            checked_git(["git", "-C", str(repo), "diff", "--exit-code", "--quiet", rev, "--", *excludes], 30, label)
        phase = "identity_untracked"
        other = checked_git(["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "--", *excludes], 20, "untracked")
        if other or sha(repo / "uv.lock") != LOCK: raise RuntimeError("unexpected core files or runtime lock mismatch")
        return head

    def legacy_identity_replay():
        # Read-only execution of the original identity Git checks, never the withdrawn launcher.
        legacy = scratch.parent / "small-vlm-launch-pr50-a01"
        excludes = [".", ":!experiments", ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"]
        calls = [(["rev-parse", "HEAD"], 20, "old_head"),
                 (["diff", "--exit-code", "--quiet", "d00bb353ea87d21a7df5dd18d16fdb37e5cb2b39", "--", *excludes], 30, "old_approved_core"),
                 (["diff", "--exit-code", "--quiet", "HEAD", "--", *excludes], 30, "old_working_tree"),
                 (["ls-files", "--others", "--exclude-standard", "--", *excludes], 20, "old_untracked")]
        results = []
        for args, seconds, label in calls:
            try:
                value = checked_git(["git", "-C", str(legacy), *args], seconds, label, legacy=True)
                results.append({"check": label, "status": "passed", "stdout_nonempty": bool(value)})
            except Exception as error:
                results.append({"check": label, "status": "failed", "error_class": type(error).__name__})
                break
        write(worker / "identity-diagnosis.json", {
            "status": "observed", "checks": results,
            "reproduced_now": any(r["status"] == "failed" for r in results),
            "historical_cause": "unresolved without the original exception; this replay records current command outcomes only",
            "old_source_training_executed": False, "old_source_modified": False})

    def prelaunch():
        gate_path = root / "prelaunch-gate.json"
        gate = read(gate_path)
        if (gate.get("schema") != "small-vlm-pr50-a02/v1" or gate.get("approved_commit") != CORE
                or gate.get("launch_commit") != launch_commit or gate.get("storage_route") != "nas-to-node-local"):
            raise RuntimeError("new attempt prelaunch identity mismatch")
        for name, item in gate["evidence"].items():
            if sha(item["path"]) != item["sha256"]: raise RuntimeError("prelaunch evidence changed: " + name)
        if not gate.get("operator_early_formal_authorized") or gate.get("smoke4_complete") is not False:
            raise RuntimeError("operator early launch decision must be explicit; Smoke4 is still pending")
        if not pilot:
            ready = read(root / "identity-smoke-x-dist-s42-a02/worker/pilot-ready.json")
            if ready.get("status") != "passed" or ready.get("launch_commit") != launch_commit or ready.get("approved_commit") != CORE:
                raise RuntimeError("single pilot has not passed")
            for path, expected in ready["evidence_sha256"].items():
                if sha(path) != expected: raise RuntimeError("pilot evidence changed")
        return gate_path

    def smoke_checkpoint(output):
        checkpoint = output / "checkpoint-4"
        state, marker = read(checkpoint / "trainer_state.json"), read(checkpoint / "checkpoint_complete.json")
        if state.get("global_step") != 4 or marker.get("global_step") != 4 or marker.get("world_size") != 4:
            raise RuntimeError("original four-step launch smoke incomplete")
        rows = [r for r in state.get("log_history", []) if "loss" in r]
        if [r.get("step") for r in rows] != [1,2,3,4]: raise RuntimeError("four original loss records required")
        for row in rows:
            for key in ("loss", "grad_norm"):
                if type(row.get(key)) not in (float,int) or not math.isfinite(row[key]): raise RuntimeError("nonfinite smoke numerics")
        expected = ["model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", "checkpoint_complete.json"]
        expected += [f"rng_state_{rank}.pth" for rank in range(4)] + [f"energon_state_rank{rank}.pt" for rank in range(4)]
        for name in expected:
            if not (checkpoint/name).is_file(): raise RuntimeError("smoke checkpoint missing state")
        return {"status":"passed", "checkpoint":str(checkpoint), "global_step":4, "world_size":4,
                "loss_records":rows, "files_sha256":{str(p):sha(p) for p in checkpoint.iterdir() if p.is_file()}}

    try:
        receipt_path = worker.parent / "submission.json"
        end = time.time() + 60
        while not receipt_path.is_file() and time.time() < end: stopped(); time.sleep(2)
        receipt = read(receipt_path); job = str(receipt.get("job_id", ""))
        manifest = setup / "manifests-a02" / f"{attempt}.yaml"
        if (not re.fullmatch(r"[0-9a-f]{16}", job) or receipt.get("attempt") != attempt
                or receipt.get("manifest_sha256") != sha(manifest)):
            raise RuntimeError("actual native submission receipt mismatch")
        if pilot: legacy_identity_replay()
        launch_commit = freeze()
        phase = "identity_submission"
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
                         ("merlin_campaign_a02.sh", "native_campaign_a02.py", "runtime_stage.py", "stage_local_dataset.py", "worker_precheck.py", "launch_smoke_validation.py")}
        profile_sha = sha(repo / "devtools/clusters/merlin.sh")
        local = Path("/tmp/small-vlm-seed-jobs") / job / attempt
        caches = {key: str(local / suffix) for key, suffix in
                  (("TORCH_EXTENSIONS_DIR","torch-extensions"),("TRITON_CACHE_DIR","triton"),
                   ("TORCHINDUCTOR_CACHE_DIR","inductor"),("CUDA_CACHE_PATH","cuda"),
                   ("XDG_CACHE_HOME","cache"),("TMPDIR","tmp"),("MSC_CACHE_DIR","msc"))}
        for path in caches.values(): Path(path).mkdir(parents=True, exist_ok=True)
        os.environ.update(caches, TMP=caches["TMPDIR"], TEMP=caches["TMPDIR"])
        gate_path = prelaunch()
        write(worker / "start.json", {"schema": "small-vlm-merlin-pr50/v1", "job_id": job,
              "scheduler": "merlin/arnold", "attempt": attempt, "arm": arm, "seed": seed,
              "native_ids": {key: os.environ.get(key) for key in ("ARNOLD_ID", "ARNOLD_TRIAL_ID", "ARNOLD_WORKER_NUM", "ARNOLD_WORKER_GPU")},
              "approved_core": CORE, "runtime_core": RUNTIME_CORE, "runtime_sha256": RUNTIME_SHA,
              "launch_commit": launch_commit, "source_sha256": source_hashes, "profile_sha256": profile_sha, "host": socket.gethostname(),
              "started_epoch": started, "deadline_epoch": deadline, "stop_at_epoch": int(deadline - 1800),
              "phase_limits_seconds": {"verified_corpus_wait": phase_wait_seconds, "local_data_stage": 7200,
                                       "release_wait": phase_wait_seconds}, "shape": {"nodes": 1, "gpus": 4, "cpus": 32, "memory_mib": 512000},
              "training": {"steps": 22667, "gradient_accumulation": 2, "tokens_per_rank": 8000},
              "no_auto_retry": True, "pilot": pilot, "local_cache_paths": caches, "prelaunch_gate_sha256": sha(gate_path)})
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
        phase = "prelaunch_recheck"
        prelaunch()
        freeze()
        if any(sha(setup / name) != value for name, value in source_hashes.items()): raise RuntimeError("prepared helper changed")
        if sha(repo / "devtools/clusters/merlin.sh") != profile_sha or sha(manifest) != receipt["manifest_sha256"]:
            raise RuntimeError("profile or submitted manifest changed")
        phase = "verify_local_data"
        run(["/usr/bin/python3", str(setup / "stage_local_dataset.py"), "verify"], "data-verify.log", 300)
        write(worker / "release-gate.json", {"status": "passed", "gate_sha256": sha(gate_path), "operator_early_formal_authorized": True, "smoke4_complete": False})
        phase = "inputs"
        run(["/usr/bin/python3", str(setup / "worker_precheck.py"), "inputs"], "inputs.log", 600)
        if pilot:
            smoke_runs = scratch / "runs" / (EXPERIMENT + "-launch-smoke-a02")
            summary = {}
            for smoke_arm in ("x-dist", "x-none", "n-dist", "n-none", "x-sig"):
                phase = "launch_smoke_" + smoke_arm
                output = smoke_runs / EXPERIMENT / smoke_arm / "0.6b/s42/cosine-smoke"
                if output.exists(): raise RuntimeError("smoke output already exists; no overwrite")
                run(["bash", str(setup / "merlin_campaign_a02.sh"), "--train"], smoke_arm+"-smoke.log", 1800,
                    {"VLM_CAMPAIGN_MODE":"smoke", "VLM_CAMPAIGN_ARM":smoke_arm, "VLM_CAMPAIGN_SEED":"42",
                     "VLM_RUNS_ROOT":str(smoke_runs), "WANDB_MODE":"offline", "VLM_WANDB_MODE":"offline"})
                summary[smoke_arm] = smoke_checkpoint(output)
            write(worker / "launch-smoke-training.json", summary)
            checkpoint = Path(summary["x-dist"]["checkpoint"])
            eval_out = smoke_runs / "eval-x-dist"
            if eval_out.exists(): raise RuntimeError("smoke eval output already exists")
            extra = {"CHECKPOINT":str(checkpoint), "EVAL_OUTPUT":str(eval_out), "CAPTIONS":str(eval_out/"capeval-captions.json"),
                     "OUTPUT_DIR":str(eval_out), "MODEL_NAME":EXPERIMENT+"-x-dist-launch-smoke-a02",
                     "LIMIT":"4", "MAX_NEW_TOKENS":"1024", "PASSES":"1", "WORKERS":"8", "WANDB_MODE":"disabled"}
            phase = "launch_smoke_eval"
            run(["bash", str(setup/"merlin_campaign_a02.sh"), "--eval"], "launch-smoke-eval.log", 1800, extra)
            phase = "launch_smoke_judge"
            run(["bash", str(setup/"merlin_campaign_a02.sh"), "--judge"], "launch-smoke-judge.log", 1200,
                {**extra,"OUTPUT_DIR":str(eval_out/"judge")})
            phase = "launch_smoke_validation"
            run(["/usr/bin/python3", str(setup/"launch_smoke_validation.py")], "launch-smoke-validation.log", 120, extra)
            freeze(); prelaunch()
            evidence = {str(worker/name):sha(worker/name) for name in
                        ("identity-diagnosis.json","launch-smoke-training.json","launch-smoke-evaluation.json","hardware.json","data-stage.json","inputs.json")}
            write(worker / "pilot-ready.json", {"status":"passed", "job_id":job,"attempt":attempt,
                  "approved_commit":CORE,"launch_commit":launch_commit,"evidence_sha256":evidence,
                  "formal_arm":"x-dist","formal_seed":42,"ready_epoch":time.time(),
                  "smoke4_complete":False,"operator_early_formal_authorized":True})
        phase = "training"
        out = scratch / "runs" / EXPERIMENT / arm / "0.6b" / f"s{seed}" / "cosine"
        if out.exists(): raise RuntimeError("existing campaign output; no automatic resume or overwrite")
        if time.time() >= deadline - 1800: raise TimeoutError("insufficient time before checkpoint stop deadline")
        run(["bash", str(setup / "merlin_campaign_a02.sh"), "--train"], "training.log", deadline - time.time() - 60)
        checkpoint = out / "checkpoint-22667"
        state, marker = read(checkpoint / "trainer_state.json"), read(checkpoint / "checkpoint_complete.json")
        if state.get("global_step") != 22667 or marker.get("global_step") != 22667 or marker.get("world_size") != 4:
            raise RuntimeError("full campaign has not completed all 22667 updates on four ranks")
        phase, code = "completed", 0
    except BaseException as error:
        error_class = type(error).__name__
        code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 2
        # Exception strings from training/auth are intentionally not printed.
        print("native-campaign-failed: " + type(error).__name__ + " phase=" + phase, flush=True)
    finally:
        terminate()
        result = {"schema": "small-vlm-merlin-pr50/v1", "scheduler": "merlin/arnold", "job_id": job,
                  "attempt": attempt, "arm": arm, "seed": seed, "status": "completed" if code == 0 else "failed",
                  "exit_code": code, "child_exit_code": child_exit_code, "phase": phase, "launch_commit": launch_commit, "approved_core": CORE,
                  "error_class":error_class, "pilot":pilot, "ended_epoch": time.time(), "artifact_sha256": {p.name: sha(p) for p in worker.iterdir() if p.is_file()}}
        write(worker / "completion.json", result)
        print("native-campaign-receipt: " + json.dumps(result, sort_keys=True), flush=True)
    return code

if __name__ == "__main__": sys.exit(main())
