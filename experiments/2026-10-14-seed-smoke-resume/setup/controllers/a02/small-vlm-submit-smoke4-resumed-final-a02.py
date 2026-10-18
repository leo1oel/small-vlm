#!/usr/bin/env python3
"""Submit only PR43's final checkpoint-100-to-200 resume after the witnessed kill.

Preparation artifact: execute explicitly on 63662 only after root review. Missing
evidence refuses immediately; a spent or uncertain submission is never retried.
"""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

os.umask(0o077)
sys.dont_write_bytecode = True
FROZEN = "66f28f1b422a778b33faa98cfbe104203faf7d62"
RECORDED = "9a941f44a89e3df9f6ae67d3e697fc73381eedab"
CORE = "8adf5a5b585891cbe1b07426694882eeb29830a4"
RUNTIME_CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
RUNTIME = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
LOCK = "47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560"
MANIFEST_SHA = 'f9f8dc412be00a80f8ffcf70986f075346ac7fbe589e0a194cf3929bb779b917'
HELPER_SHA = "54d71fda754a5e54c9b647ab7d0ab121f22297af26f7c11cc5af26abd1b22ed2"
SMOKE1_FROZEN = "1bc1637e464ea0a835fafa54a9d5ed2c86790cf8"
SMOKE1_JOB = "4d8253a5de242374"
EXPERIMENT = "2026-10-14-seed-smoke-resume"
MODE = "resumed-final"
TARGET = 200
ATTEMPT = "smoke4-resumed-final-a02"
BASE = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai")
SCRATCH = BASE / "small-vlm-seed"
REPO = BASE / "small-vlm-launch-smoke4-a02"
SETUP = REPO / "experiments" / EXPERIMENT / "setup"
EXPERIMENT_ROOT = SCRATCH / "setup" / EXPERIMENT / "a02"
ROOT = EXPERIMENT_ROOT / ATTEMPT
GATE = EXPERIMENT_ROOT / "prelaunch-gate.json"
RUN_ROOT = SCRATCH / "runs" / (EXPERIMENT + "-a02")
CHECK_OUTPUT = RUN_ROOT / "resume-check/control/fp32/resume-check"
OUTPUT = RUN_ROOT / "resumed/control/fp32/full"
MANIFEST = SETUP / "merlin-smoke4-resumed-final.yaml"
HELPER = SETUP / "native_smoke4.py"
DATA = SCRATCH / "datasets/encoder-recap-clean-v1/download-completion.json"
SMOKE1_SETUP = SCRATCH / "setup/smoke1-train-local-a02/prelaunch-gate.json"
SMOKE1_PREFIX = Path("experiments/2026-10-14-seed-onboarding-smoke/setup")
# Completion attempt, actual native allocation/submission attempt, manifest, hash.
UPSTREAM = {
    "smoke1_precheck": (
        "train-precheck-local-a02", "smoke1-local-allocation-a02",
        "merlin-smoke1-local-allocation.yaml",
        "c19965e3a1427ca5c84f0c9e1ca43d43d570913bb3c9a7b58b8fda757f4f9e8f"),
    "smoke1_four_image_eval": (
        "four-image-eval-a02", "four-image-eval-a02", "merlin-four-image-eval.yaml",
        "9541d31b045335ef06fe7c8efdf3b094b4846568ca1ce9a7aa96d6adb28ae2f2"),
    "smoke1_four_image_judge": (
        "four-image-judge-a02", "four-image-judge-a02", "merlin-four-image-judge.yaml",
        "2cf886706e6ef493be4e7be12de3a0b80a670a1044fec6073821d49770edabb1"),
}
FIRST_ROOT = EXPERIMENT_ROOT / "smoke4-resume-first-a02"
FIRST_COMPLETION = FIRST_ROOT / "worker/completion.json"
FIRST_JOB = "0b20acc864ad3572"
FIRST_SUBMISSION_SHA = "80008b24f900028b7393f47e30334d9c18c494369d35705cbfb2370f926f775d"
ROOT_GATE_SHA = "ffeb3e97260a15e813e31aec79e850dfef227d4e3e4fb7b414e856d50f3a659a"
SECOND_ROOT = EXPERIMENT_ROOT / "smoke4-resume-second-a02"
SECOND_COMPLETION = SECOND_ROOT / "worker/completion.json"
RESUMED_FIRST = EXPERIMENT_ROOT / "smoke4-resumed-first-a02/worker/completion.json"
KILLED = EXPERIMENT_ROOT / "smoke4-resumed-kill-a02/worker/completion.json"
STRAIGHT = EXPERIMENT_ROOT / "smoke4-straight-a02/worker/completion.json"
RETRY_AUDIT = EXPERIMENT_ROOT / "approval-retry-a02.json"
RETRY_AUDIT_SHA = "e2b51d756f79ba9d97b566d71b08c70f61c612e3bf97bdf1c4358092750dd454"
observed = {}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(8 << 20), b""):
            digest.update(part)
    value = digest.hexdigest()
    if path in observed:
        require(observed[path] == value, "evidence changed during validation")
    observed[path] = value
    return value


def read(path):
    sha(path)
    return json.loads(Path(path).read_text())


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL,
        timeout=30, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).strip()


def frozen(repo, head):
    require(git(repo, "rev-parse", "HEAD") == head, "frozen checkout HEAD")
    require(not git(repo, "status", "--porcelain", "--untracked-files=all"),
            "frozen checkout is not clean")


def unspent():
    require(not any(path.exists() for path in
                    (ROOT / "STOP", EXPERIMENT_ROOT / "STOP", EXPERIMENT_ROOT.parent / "STOP", SCRATCH / "setup/STOP")),
            "STOP requested")
    for name in ("submission-attempt.json", "submission.json", "submission.log",
                 "submission-error.json", "worker"):
        require(not (ROOT / name).exists() and not (ROOT / name).is_symlink(), "attempt already used")
    require(FIRST_COMPLETION.is_file(), "first resume-check completion is missing")
    require(SECOND_COMPLETION.is_file(), "second resume-check completion is missing")
    require(CHECK_OUTPUT.is_dir(), "completed resume-check output is missing")
    require(RESUMED_FIRST.is_file() and OUTPUT.is_dir(), "actual first100 output/completion missing")
    require(KILLED.is_file() and STRAIGHT.is_file(), "actual kill and straight200 completions missing")



def upstream_evidence(gate):
    require(gate["smoke1_setup_gate"]["path"] == str(SMOKE1_SETUP),
            "canonical a02 setup gate")
    jobs = {}
    for key, (attempt, native_attempt, manifest_name, manifest_sha) in UPSTREAM.items():
        path = SCRATCH / "setup" / attempt / "worker/completion.json"
        native_path = SCRATCH / "setup" / native_attempt / "submission.json"
        repo = BASE / ("small-vlm-launch-" + native_attempt)
        require(gate[key]["path"] == str(path) and gate[key]["sha256"] == sha(path),
                "canonical a02 completion hash")
        completed, submitted = read(path), read(native_path)
        frozen(repo, SMOKE1_FROZEN)
        require(sha(repo / SMOKE1_PREFIX / manifest_name) == manifest_sha,
                "upstream frozen manifest")
        job = completed.get("job_id")
        require(re.fullmatch(r"[0-9a-f]{16}", str(job or ""))
                and completed.get("attempt") == attempt
                and completed.get("paths", {}).get("REPO") == str(repo)
                and completed.get("paths", {}).get("VLM_SUBMISSION_RECEIPT") == str(native_path)
                and submitted.get("job_id") == job and submitted.get("status") == "submitted"
                and submitted.get("exit_code") == 0 and submitted.get("attempt") == native_attempt
                and submitted.get("launch_commit") == SMOKE1_FROZEN
                and submitted.get("manifest_sha256") == manifest_sha,
                "actual native upstream identity")
        if key == "smoke1_precheck":
            require(job == SMOKE1_JOB and completed.get("allocation_attempt") == native_attempt,
                    "actual Smoke1 a02 allocation")
        else:
            require(completed.get("checkout_commit") == SMOKE1_FROZEN,
                    "upstream evaluation source HEAD")
        require(completed.get("source_sha256") and completed.get("artifact_sha256"),
                "upstream source/artifact hashes missing")
        for name, expected in completed["source_sha256"].items():
            relative = Path(name)
            require(not relative.is_absolute() and ".." not in relative.parts,
                    "upstream source path")
            require(sha(repo / relative) == expected, "upstream source changed")
        for name, expected in completed["artifact_sha256"].items():
            require(Path(name).name == name, "upstream artifact path")
            require(sha(path.parent / name) == expected, "upstream artifact changed")
        jobs[key] = {"job_id": job, "completion_path": str(path),
                     "completion_sha256": sha(path), "submission_path": str(native_path),
                     "submission_sha256": sha(native_path)}
    return jobs


def first_evidence(sources):
    submitted = read(FIRST_ROOT / "submission.json")
    require(sha(FIRST_ROOT / "submission.json") == FIRST_SUBMISSION_SHA
            and submitted.get("status") == "submitted" and submitted.get("exit_code") == 0
            and submitted.get("job_id") == FIRST_JOB and submitted.get("attempt") == "smoke4-resume-first-a02"
            and submitted.get("launch_commit") == FROZEN
            and submitted.get("manifest_sha256") == sha(SETUP / "merlin-smoke4-resume-first.yaml")
            and submitted.get("upstream_gate", {}).get("gate_sha256") == ROOT_GATE_SHA,
            "actual first resume-check submission changed")
    require(sha(FIRST_COMPLETION) == "1c5453c4a9f007b4f87b04abb33e3f83ebb3d2a21b14e0bda72cd14fcc081512", "reviewed first completion changed")
    completed = read(FIRST_COMPLETION)
    require(completed.get("schema") == "small-vlm-merlin-smoke4/v1"
            and completed.get("scheduler") == "merlin/arnold" and completed.get("status") == "passed"
            and completed.get("exit_code") == 0 and completed.get("child_exit_code") == 0
            and completed.get("phase") == "completed" and completed.get("error_class") is None
            and completed.get("job_id") == FIRST_JOB and completed.get("attempt") == "smoke4-resume-first-a02"
            and completed.get("mode") == "resume-first" and completed.get("approved_commit") == CORE
            and completed.get("launch_commit") == FROZEN and completed.get("runtime_core") == RUNTIME_CORE
            and completed.get("runtime_sha256") == RUNTIME,
            "first resume-check has not actually passed")
    artifacts = completed.get("artifact_sha256", {})
    require({"start.json", "training-result.json", "training-trace.json", "prelaunch-gate.json",
             "runtime.json", "hardware.json", "data-stage.json", "data-files.json"} <= set(artifacts),
            "first resume-check evidence is incomplete")
    for name, expected in artifacts.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts,
                "first resume-check artifact path")
        require(sha(FIRST_COMPLETION.parent / relative) == expected,
                "first resume-check artifact changed")
    start = read(FIRST_COMPLETION.parent / "start.json")
    expected_training = {
        "launcher": "devtools/train_precision_control.slurm", "arguments": ["control", "fp32", "resume-check"],
        "seed": 42, "nproc": 4, "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
        "schedule_horizon": 22667, "segment_steps": 4, "resume": 0}
    require(start.get("job_id") == FIRST_JOB and start.get("mode") == "resume-first"
            and start.get("launch_commit") == FROZEN and start.get("approved_commit") == CORE
            and start.get("runtime_sha256") == RUNTIME and start.get("source_sha256") == sources
            and start.get("shape") == {"nodes": 1, "gpus": 4, "cpus": 32, "memory_mib": 512000}
            and start.get("training") == expected_training and start.get("run_root") == str(RUN_ROOT)
            and start.get("output") == str(CHECK_OUTPUT), "first resume-check frozen source/shape")
    result = read(FIRST_COMPLETION.parent / "training-result.json")
    require(result.get("status") == "completed" and result.get("global_step") == 4
            and result.get("world_size") == 4 and result.get("checkpoint") == str(CHECK_OUTPUT / "checkpoint-4")
            and result.get("first_logged_step") == 1 and result.get("first_progress_update") == 1
            and result.get("checkpoint_files_sha256"), "actual first four-update checkpoint result")
    prior_gate = read(FIRST_COMPLETION.parent / "prelaunch-gate.json")
    require(prior_gate.get("gate_sha256") == ROOT_GATE_SHA
            and prior_gate.get("prior_completion_sha256") == {}, "first worker published-gate linkage")
    return {"job_id": FIRST_JOB, "attempt": "smoke4-resume-first-a02",
            "submission_sha256": sha(FIRST_ROOT / "submission.json"),
            "completion_path": str(FIRST_COMPLETION), "completion_sha256": sha(FIRST_COMPLETION),
            "training_result_sha256": sha(FIRST_COMPLETION.parent / "training-result.json"),
            "checkpoint": str(CHECK_OUTPUT / "checkpoint-4"), "loaded_step": 4, "target_step": 8}


def second_evidence(sources):
    first = first_evidence(sources)
    require(sha(SECOND_ROOT / "submission.json") == "ef6a0c1c2268f9ddccb9e33b52b14cd4c8398627c6ca3da4031ed6b9768b8c39", "reviewed second submission changed")
    submitted = read(SECOND_ROOT / "submission.json")
    job = submitted.get("job_id")
    require(job == "22e465e5cd6a3489", "actual reviewed second job identity")
    require(re.fullmatch(r"[0-9a-f]{16}", str(job or "")) and job != FIRST_JOB
            and submitted.get("status") == "submitted" and submitted.get("exit_code") == 0
            and submitted.get("attempt") == "smoke4-resume-second-a02"
            and submitted.get("launch_commit") == FROZEN
            and submitted.get("manifest_sha256") == sha(SETUP / "merlin-smoke4-resume-second.yaml"),
            "actual second resume-check native submission")
    submission_gate = submitted.get("upstream_gate", {})
    require(submission_gate.get("gate_sha256") == ROOT_GATE_SHA
            and submission_gate.get("prior_completion_sha256") == {"resume-first": sha(FIRST_COMPLETION)}
            and submission_gate.get("predecessor", {}).get("job_id") == FIRST_JOB
            and submission_gate.get("predecessor", {}).get("completion_sha256") == sha(FIRST_COMPLETION),
            "second submission must bind the actual first resume-check")
    require(sha(SECOND_COMPLETION) == "3da93c82b7a5b9ddb1f789c341c39d0e397a8266de1ae255d54c6cf1c34d008f", "reviewed second completion changed")
    completed = read(SECOND_COMPLETION)
    require(all(completed.get(key) == value for key, value in {
        "schema": "small-vlm-merlin-smoke4/v1", "scheduler": "merlin/arnold",
        "status": "passed", "exit_code": 0, "child_exit_code": 0,
        "phase": "completed", "error_class": None, "job_id": job,
        "attempt": "smoke4-resume-second-a02", "mode": "resume-second",
        "approved_commit": CORE, "launch_commit": FROZEN,
        "runtime_core": RUNTIME_CORE, "runtime_sha256": RUNTIME,
    }.items()), "own second resume-check has not actually passed")
    artifacts = completed.get("artifact_sha256", {})
    require({"start.json", "training-result.json", "training-trace.json", "prelaunch-gate.json",
             "runtime.json", "hardware.json", "data-stage.json", "data-files.json"} <= set(artifacts),
            "second resume-check evidence is incomplete")
    for name, expected in artifacts.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts,
                "second resume-check artifact path")
        require(sha(SECOND_COMPLETION.parent / relative) == expected,
                "second resume-check artifact changed")
    start = read(SECOND_COMPLETION.parent / "start.json")
    expected_training = {
        "launcher": "devtools/train_precision_control.slurm", "arguments": ["control", "fp32", "resume-check"],
        "seed": 42, "nproc": 4, "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
        "schedule_horizon": 22667, "segment_steps": 4, "resume": 1}
    require(start.get("job_id") == job and start.get("mode") == "resume-second"
            and start.get("launch_commit") == FROZEN and start.get("approved_commit") == CORE
            and start.get("runtime_sha256") == RUNTIME and start.get("source_sha256") == sources
            and start.get("shape") == {"nodes": 1, "gpus": 4, "cpus": 32, "memory_mib": 512000}
            and start.get("training") == expected_training and start.get("run_root") == str(RUN_ROOT)
            and start.get("output") == str(CHECK_OUTPUT), "second resume-check frozen source/shape")
    result = read(SECOND_COMPLETION.parent / "training-result.json")
    require(result.get("status") == "completed" and result.get("global_step") == 8
            and result.get("world_size") == 4 and result.get("checkpoint") == str(CHECK_OUTPUT / "checkpoint-8")
            and result.get("first_logged_step") == 5 and result.get("first_progress_update") == 5
            and result.get("checkpoint_files_sha256"), "actual second resume-check step-five-to-eight result")
    prior_gate = read(SECOND_COMPLETION.parent / "prelaunch-gate.json")
    require(prior_gate.get("gate_sha256") == ROOT_GATE_SHA
            and prior_gate.get("prior_completion_sha256") == {"resume-first": sha(FIRST_COMPLETION)},
            "second worker published-gate and predecessor linkage")
    return {"job_id": job, "attempt": "smoke4-resume-second-a02",
            "submission_sha256": sha(SECOND_ROOT / "submission.json"),
            "completion_path": str(SECOND_COMPLETION), "completion_sha256": sha(SECOND_COMPLETION),
            "training_result_sha256": sha(SECOND_COMPLETION.parent / "training-result.json"),
            "checkpoint": str(CHECK_OUTPUT / "checkpoint-8"),
            "first_logged_step": 5, "completed_step": 8, "first_resume_check": first}



def segment_evidence(prior_mode, sources, prior_hashes):
    family, segment, resume, loaded, target = {
        "resumed-first": ("resumed", 100, 0, 0, 100),
        "straight": ("straight", 200, 0, 0, 200),
        "resumed-kill": ("resumed", 100, 1, 100, 200),
    }[prior_mode]
    attempt = "smoke4-" + prior_mode + "-a02"
    parent = EXPERIMENT_ROOT / attempt
    completion_path = parent / "worker/completion.json"
    output = RUN_ROOT / family / "control/fp32/full"
    submitted = read(parent / "submission.json")
    job = submitted.get("job_id")
    require(re.fullmatch(r"[0-9a-f]{16}", str(job or ""))
            and job not in (FIRST_JOB, read(SECOND_COMPLETION)["job_id"])
            and submitted.get("status") == "submitted" and submitted.get("exit_code") == 0
            and submitted.get("attempt") == attempt and submitted.get("launch_commit") == FROZEN
            and submitted.get("manifest_sha256") == sha(SETUP / ("merlin-smoke4-" + prior_mode + ".yaml")),
            "actual full-segment native submission")
    submission_gate = submitted.get("upstream_gate", {})
    require(submission_gate.get("gate_sha256") == ROOT_GATE_SHA
            and submission_gate.get("prior_completion_sha256") == prior_hashes,
            "full-segment submission predecessor linkage")
    killed = prior_mode == "resumed-kill"
    reviewed = {
        "resumed-first": ("eb16749b077d80bc", "0555cc620ffb8a2b2ec880ba9d6deddb3263c04437e436a23978611ff16736a1", "09cd795a24ff6d6509437c576a5566c8f2ea78f98697aaf952787ed307208534", "c18c2342a0a99a9a22d89a51754c95486eb13723920201ae30a3d9c6c1f32abd"),
        "straight": ("5bec68137d796aa6", "9ed3a3e5ff3041317d0ba83cf84e37b1463cbb5c9b1d84d40fdca5d50018eb5c", "4a29e3c33167113dd80ffa644bd098bb11fabdf8a1d0ff4e95fd1dbd0b25a3a5", "b2604fb3ff61f7888ef636ed16e8e343d3041280bfd3193d4b54f100a4d11005"),
        "resumed-kill": ("5020fb286d926cd0", "a9977f2496eb42f2fa2617f4e3f3d0aac113c1ddffee084aab3b60326265185d", "bd2c038dcaa7b116d7e06de9846b25d71effc471e0e884bb7a91f41438a98a2d", "2e273f355ca0c16682522fabe53668fa1555f6110b620764ec5bdeb3044b607f"),
    }[prior_mode]
    require(job == reviewed[0] and sha(completion_path) == reviewed[1]
            and sha(parent / "submission.json") == reviewed[2]
            and sha(completion_path.parent / "training-result.json") == reviewed[3],
            "reviewed actual full-segment identity and results")
    completed = read(completion_path)
    require(all(completed.get(key) == value for key, value in {
        "schema": "small-vlm-merlin-smoke4/v1", "scheduler": "merlin/arnold",
        "status": "killed_as_requested" if killed else "passed", "exit_code": 0,
        "phase": "completed", "error_class": None, "job_id": job, "attempt": attempt,
        "mode": prior_mode, "approved_commit": CORE, "launch_commit": FROZEN,
        "runtime_core": RUNTIME_CORE, "runtime_sha256": RUNTIME,
    }.items()), "actual full-segment completion identity/status")
    child_exit = completed.get("child_exit_code")
    require(type(child_exit) is int and (child_exit != 0 if killed else child_exit == 0),
            "original child termination outcome")
    artifacts = completed.get("artifact_sha256", {})
    required = {"start.json", "training-result.json", "training-trace.json", "prelaunch-gate.json",
                "runtime.json", "hardware.json", "data-stage.json", "data-files.json", "original-training.log"}
    if killed:
        required.add("kill-request.json")
    require(required <= set(artifacts), "full-segment evidence incomplete")
    for name, expected in artifacts.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "full-segment artifact path")
        require(sha(completion_path.parent / relative) == expected, "full-segment artifact changed")
    start = read(completion_path.parent / "start.json")
    expected_training = {
        "launcher": "devtools/train_precision_control.slurm", "arguments": ["control", "fp32", "full"],
        "seed": 42, "nproc": 4, "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
        "schedule_horizon": 22667, "segment_steps": segment, "resume": resume}
    require(start.get("job_id") == job and start.get("mode") == prior_mode
            and start.get("launch_commit") == FROZEN and start.get("approved_commit") == CORE
            and start.get("runtime_sha256") == RUNTIME and start.get("source_sha256") == sources
            and start.get("shape") == {"nodes": 1, "gpus": 4, "cpus": 32, "memory_mib": 512000}
            and start.get("training") == expected_training and start.get("run_root") == str(RUN_ROOT)
            and start.get("output") == str(output), "full-segment frozen source/shape")
    consumed_gate = read(completion_path.parent / "prelaunch-gate.json")
    require(consumed_gate.get("gate_sha256") == ROOT_GATE_SHA
            and consumed_gate.get("prior_completion_sha256") == prior_hashes,
            "full-segment worker predecessor linkage")
    result = read(completion_path.parent / "training-result.json")
    trace = read(completion_path.parent / "training-trace.json")
    saved_step = loaded if killed else target
    require(result.get("status") == ("killed_as_requested" if killed else "completed")
            and result.get("global_step") == saved_step
            and result.get("checkpoint") == str(output / ("checkpoint-" + str(saved_step)))
            and result.get("checkpoint_files_sha256"), "actual full-segment saved checkpoint")
    require(trace.get("status") == "observed" and trace.get("loaded_step") == loaded
            and trace.get("target_step") == target and trace.get("child_exit_code") == child_exit
            and trace.get("intentional_kill") is killed
            and trace.get("first_logged_step") == loaded + 1
            and trace.get("first_progress_update") == loaded + 1,
            "observed original training start and termination")
    if killed:
        request = read(completion_path.parent / "kill-request.json")
        observed = result.get("kill", {})
        require(request and all(observed.get(key) == value for key, value in request.items())
                and request.get("status") == "signal_sent" and request.get("job_id") == job
                and request.get("signal") == "SIGTERM" and request.get("loaded_checkpoint_step") == 100
                and type(request.get("child_pid")) is int and request["child_pid"] > 0
                and request.get("process_group") == request["child_pid"]
                and type(request.get("observed_progress_step")) is int
                and 130 <= request["observed_progress_step"] < 200
                and request["observed_progress_step"] in trace.get("progress_steps", [])
                and type(request.get("numeric_loss_records")) is int
                and 30 <= request["numeric_loss_records"] <= len(trace.get("loss_records", [])),
                "real original process-group kill in the prescribed observed window")
        first_result = read(EXPERIMENT_ROOT / "smoke4-resumed-first-a02/worker/training-result.json")
        require(result["checkpoint_files_sha256"] == first_result["checkpoint_files_sha256"],
                "killed segment must preserve the original checkpoint-100 inventory")
    else:
        require(result.get("world_size") == 4 and result.get("first_logged_step") == 1
                and result.get("first_progress_update") == 1 and len(trace.get("loss_records", [])) == target,
                "completed full-segment update history")
    return {"job_id": job, "attempt": attempt, "completion_path": str(completion_path),
            "completion_sha256": sha(completion_path), "submission_sha256": sha(parent / "submission.json"),
            "training_result_sha256": sha(completion_path.parent / "training-result.json"),
            "status": completed["status"], "checkpoint": result["checkpoint"],
            "original_training_log_sha256": sha(completion_path.parent / "original-training.log")}


def exact_worker_gate(helper, sources):
    # Execute only the unchanged frozen prior_gate block and nested validation
    # functions. The exact resume gate checks original checkpoint-100 bytes,
    # refuses later checkpoints/restore bypasses and binds each actual predecessor.
    # Afterwards reuse its checkpoint checker for predecessor checkpoint histories.
    # No identity wait, worker output, staging, CUDA or training runs here.
    tree = ast.parse(HELPER.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    phase_try = next(n for n in main.body if isinstance(n, ast.Try))
    definitions = [next(n for n in main.body if isinstance(n, ast.FunctionDef) and n.name == name)
                   for name in ("artifact", "prior", "checkpoint")]

    def phase(node, value):
        return (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "phase"
                and isinstance(node.value, ast.Constant) and node.value.value == value)

    begin = next(i for i, n in enumerate(phase_try.body) if phase(n, "prior_gate"))
    end = next(i for i, n in enumerate(phase_try.body) if phase(n, "local_preparation"))
    require(begin < end, "frozen gate boundaries")
    captured = {}

    def capture(path, value):
        require(Path(path) == ROOT / "worker/prelaunch-gate.json" and not captured,
                "unexpected gate output")
        captured.update(value)

    namespace = dict(vars(helper))
    namespace.update(repo=REPO, scratch=SCRATCH, setup=SETUP, root=EXPERIMENT_ROOT,
                     worker=ROOT / "worker", mode=MODE, resume=1, loaded=100,
                     head=FROZEN, run_root=RUN_ROOT, out=OUTPUT, sources=sources,
                     read=read, sha=sha, write=capture)
    block = ast.Module(body=[*definitions, *phase_try.body[begin:end]], type_ignores=[])
    exec(compile(block, str(HELPER) + ":prior_gate", "exec"), namespace)
    require(captured.get("status") == "passed"
            and captured.get("gate_sha256") == ROOT_GATE_SHA
            and captured.get("prior_completion_sha256") == expected_prior_hashes(),
            "frozen full-run predecessor gate")
    namespace["out"] = CHECK_OUTPUT
    result = read(SECOND_COMPLETION.parent / "training-result.json")
    namespace["checkpoint"](8, result["checkpoint_files_sha256"])
    namespace["out"] = RUN_ROOT / "straight/control/fp32/full"
    straight = read(STRAIGHT.parent / "training-result.json")
    namespace["checkpoint"](200, straight["checkpoint_files_sha256"])
    return captured

def expected_prior_hashes():
    values = {"resume-second": sha(SECOND_COMPLETION), "resumed-first": sha(RESUMED_FIRST)}
    values.update({"resumed-kill": sha(KILLED), "straight": sha(STRAIGHT)})
    return values


def retry_evidence():
    require(sha(RETRY_AUDIT) == RETRY_AUDIT_SHA, "reviewed retry audit changed")
    evidence = read(RETRY_AUDIT)
    require(evidence.get("schema") == "small-vlm-smoke4-retry-audit/v1"
            and evidence.get("status") == "passed"
            and evidence.get("approved_core") == CORE
            and evidence.get("launch_commit") == FROZEN
            and evidence.get("helper_sha256") == HELPER_SHA
            and evidence.get("storage_route") == "nas-to-node-local"
            and evidence.get("outside_allowed_paths") == [], "reviewed retry source identity")
    failed = evidence["prior_failed_completion"]
    require(sha(failed["path"]) == failed["sha256"], "original failed attempt changed")
    actual = read(failed["path"])
    require(actual.get("status") == "failed" and actual.get("exit_code") == 2
            and actual.get("job_id") == failed["job_id"], "original failed attempt identity")
    for name, expected in evidence["unchanged_source_sha256"].items():
        require(sha(REPO / name) == expected, "original training or staging source changed")
    for name, expected in evidence["manifest_sha256"].items():
        require(sha(SETUP / name) == expected, "a02 manifest changed")
    return {"path": str(RETRY_AUDIT), "sha256": RETRY_AUDIT_SHA}

def validate():
    unspent()
    frozen(REPO, FROZEN)
    require(not git(REPO, "diff", "--name-only", CORE, "HEAD", "--", ".", ":!experiments",
                    ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"),
            "PR43 approved core changed")
    require(sha(MANIFEST) == MANIFEST_SHA and sha(HELPER) == HELPER_SHA,
            "frozen exact four-GPU full-segment manifest/helper")
    require(sha(REPO / "uv.lock") == LOCK, "runtime lock")
    readme = REPO / "experiments" / EXPERIMENT / "README.md"
    sha(readme)
    text = readme.read_text()
    require(re.search(r"^commit: *" + RECORDED + r" *$", text, re.M)
            and re.search(r"^runner: *seed *$", text, re.M), "recorded PR43 approval/runner")
    gate = read(GATE)  # Existing root publication only; this controller never creates a gate.
    require(sha(GATE) == ROOT_GATE_SHA, "actual published root gate changed")
    jobs = upstream_evidence(gate)
    retry = retry_evidence()
    require(retry in gate.get("approval_sync", {}).get("evidence", []), "retry audit absent from root gate")
    dataset = read(DATA)
    require(dataset.get("status") == "verified" and len(dataset.get("files", [])) == 2116,
            "actual complete NAS corpus receipt")
    os.environ.update(REPO=str(REPO), VLM_SCRATCH=str(SCRATCH), VLM_SMOKE4_MODE=MODE,
                      VLM_RUNTIME_SHA256=RUNTIME, VLM_DATA_RECEIPT=str(DATA),
                      VLM_NAS_RECAP=str(DATA.parent),
                      VLM_RECAP_WDS="/tmp/small-vlm-seed-data/encoder-recap-clean-v1",
                      VLM_OP_TOKEN_FILE=str(SCRATCH / "private/runners-token"))
    spec = importlib.util.spec_from_file_location("frozen_smoke4", HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)  # Pinned stdlib definitions only; main() is not invoked.
    require(helper.CORE == CORE and helper.RUNTIME_CORE == RUNTIME_CORE
            and helper.RUNTIME_SHA == RUNTIME and helper.LOCK == LOCK
            and helper.EXPERIMENT == EXPERIMENT
            and helper.MODES[MODE] == ("resumed", "full", 1, 100, TARGET, 100, 1800),
            "frozen helper contract")
    sources = {str(p.relative_to(REPO)): sha(p) for p in SETUP.iterdir() if p.is_file()}
    for name in ("uv.lock", "devtools/train_precision_control.slurm", "devtools/train_precision_control.py",
                 "devtools/clusters/merlin.sh", f"experiments/{EXPERIMENT}/check_resume.py"):
        sources[name] = sha(REPO / name)
    predecessor = second_evidence(sources)
    second_hash = {"resume-second": sha(SECOND_COMPLETION)}
    segments = {"resumed-first": segment_evidence("resumed-first", sources, second_hash)}
    segments["resumed-kill"] = segment_evidence("resumed-kill", sources,
        {**second_hash, "resumed-first": sha(RESUMED_FIRST)})
    segments["straight"] = segment_evidence("straight", sources, second_hash)
    require(len({predecessor["job_id"], FIRST_JOB, *(item["job_id"] for item in segments.values())})
            == len(segments) + 2, "each original invocation needs a distinct native job")
    checked = exact_worker_gate(helper, sources)
    for path in list(observed):
        sha(path)
    frozen(REPO, FROZEN)
    unspent()
    return {"gate_path": str(GATE), "gate_sha256": sha(GATE), "actual_upstream": jobs,
            "data_receipt_sha256": sha(DATA), "frozen_helper_sha256": HELPER_SHA,
            "predecessor": predecessor, "completed_segments": segments,
            "prior_completion_sha256": checked["prior_completion_sha256"],
            "approval_sync": {"status": checked["approval_sync"]["status"],
                              "recorded_commit": checked["approval_sync"]["recorded_commit"],
                              "evidence": [{"path": e["path"], "sha256": e["sha256"]}
                                           for e in checked["approval_sync"]["evidence"]]}}


def create_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main():
    try:
        upstream = validate()
    except Exception as error:
        raise SystemExit("submission refused: missing/mismatched prerequisite ("
                         + type(error).__name__
                         + "); require both actual resume checks, passed first100 and straight200, witnessed kill, unchanged checkpoint100 and exact PR43 gate evidence") from None
    ROOT.mkdir(parents=True, exist_ok=True)
    command = ["/usr/local/bin/mlx", "job", "submitv2", "--path", str(MANIFEST)]
    create_json(ROOT / "submission-attempt.json", {
        "attempt": ATTEMPT, "manifest_sha256": MANIFEST_SHA, "launch_commit": FROZEN,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": command, "upstream_gate": upstream})
    try:
        # Private create-only raw log preserves partial output even on timeout.
        with (ROOT / "submission.log").open("xb") as raw_log:
            process = subprocess.run(command, stdout=raw_log, stderr=subprocess.STDOUT, timeout=180)
            raw_log.flush()
            os.fsync(raw_log.fileno())
        raw = (ROOT / "submission.log").read_text(errors="replace")
        ids = list(dict.fromkeys(re.findall(r"/development/instance/jobs/([0-9a-f]{16})", raw)))
        receipt = {
            "attempt": ATTEMPT, "job_id": ids[0] if len(ids) == 1 else None, "job_ids": ids,
            "manifest_sha256": MANIFEST_SHA, "launch_commit": FROZEN, "exit_code": process.returncode,
            "status": "submitted" if process.returncode == 0 and len(ids) == 1 else "failed_or_ambiguous",
            "submitted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "upstream_gate": upstream}
        create_json(ROOT / "submission.json", receipt)
    except Exception as error:
        create_json(ROOT / "submission-error.json", {
            "error_class": type(error).__name__, "outcome": "unknown; inspect platform before retry"})
        raise SystemExit("submission outcome unknown; inspect platform before retry") from None
    print(json.dumps(receipt, sort_keys=True), flush=True)
    if receipt["status"] != "submitted":
        raise SystemExit("submission failed or ambiguous; inspect platform before retry")


if __name__ == "__main__":
    main()
