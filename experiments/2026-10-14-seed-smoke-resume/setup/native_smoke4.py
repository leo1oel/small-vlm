#!/usr/bin/env python3
"""Six native Smoke 4 invocations, real dependency receipts and a witnessed group kill."""
import ast
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time

EXPERIMENT = "2026-10-14-seed-smoke-resume"
CORE = "8adf5a5b585891cbe1b07426694882eeb29830a4"
RUNTIME_CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
RUNTIME_SHA = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
LOCK = "47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560"
# family, original mode, RESUME, loaded step, target step, segment steps, train timeout
MODES = {
    "resume-first": ("resume-check", "resume-check", 0, 0, 4, 4, 2700),
    "resume-second": ("resume-check", "resume-check", 1, 4, 8, 4, 2700),
    "straight": ("straight", "full", 0, 0, 200, 200, 1800),
    "resumed-first": ("resumed", "full", 0, 0, 100, 100, 1800),
    "resumed-kill": ("resumed", "full", 1, 100, 200, 100, 1800),
    "resumed-final": ("resumed", "full", 1, 100, 200, 100, 1800),
}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    pending = path.with_name(path.name + ".partial")
    with pending.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    os.link(pending, path)
    pending.unlink()


def files(path):
    paths = sorted(p for p in Path(path).rglob("*") if p.is_file())
    if not paths or any(p.is_symlink() for p in paths):
        raise RuntimeError("checkpoint files missing or symlinked")
    return {str(p.relative_to(path)): sha(p) for p in paths}


def numeric_training_row(text):
    """Accept the pinned Transformers callback's finite numeric display strings."""
    row = ast.literal_eval(text)
    if not isinstance(row, dict) or "loss" not in row:
        raise RuntimeError("invalid numeric training log")
    converted = {}
    for key, value in row.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
            raise RuntimeError("invalid numeric training log")
        if isinstance(value, str):
            if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value):
                raise RuntimeError("nonfinite or nonnumeric training log")
            value = float(value)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise RuntimeError("nonfinite or nonnumeric training log")
        converted[key] = value
    return converted, isinstance(row["loss"], str)


def console_loss_matches(logged_loss, state_loss, display_string):
    # Transformers 5.19.0 ProgressCallback/PrinterCallback renders float values
    # with .4g. Scientific comparisons continue to use full trainer_state values.
    expected = float(f"{state_loss:.4g}") if display_string else state_loss
    return logged_loss == expected


def main():
    repo, scratch = Path(os.environ["REPO"]), Path(os.environ["VLM_SCRATCH"])
    setup = repo / "experiments" / EXPERIMENT / "setup"
    mode = os.environ["VLM_SMOKE4_MODE"]
    family, original_mode, resume, loaded, target, segment, train_seconds = MODES[mode]
    attempt = "smoke4-" + mode + "-a02"
    root = scratch / "setup" / EXPERIMENT / "a02"
    worker = root / attempt / "worker"
    worker.mkdir(parents=True, exist_ok=False)
    run_root = scratch / "runs" / (EXPERIMENT + "-a02")
    out = run_root / family / "control/fp32" / original_mode
    outer = 12000 if original_mode == "resume-check" else 10800
    started = float(os.environ["VLM_ALLOCATION_STARTED_EPOCH"])
    deadline = started + outer
    job, head, phase, code, child_exit = None, None, "identity", 2, None
    error_class, subprocess_returncode, timeout_seconds = None, None, None
    active = None
    interrupted_at = None
    sources = {}
    os.environ.update(VLM_WORKER_DIR=str(worker), VLM_SMOKE_DIR=str(worker),
                      VLM_SMOKE_ATTEMPT=attempt, VLM_APPROVED_COMMIT=CORE,
                      VLM_SMOKE_STARTED_AT=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                      VLM_EXPECTED_GPUS="4", VLM_ARM=family, NPROC="4", RESUME=str(resume),
                      VLM_SEGMENT_STEPS=str(segment), VLM_ORIGINAL_MODE=original_mode,
                      PRECISION_CONTROL_ROOT=str(run_root / family),
                      VLM_STOP_AT=str(int(deadline - 300)))

    def stopped():
        if (root.parent / "STOP").exists() or (root / "STOP").exists() or (worker.parent / "STOP").exists() or (scratch / "setup/STOP").exists():
            raise RuntimeError("STOP requested")
        if time.time() >= deadline - 60:
            raise TimeoutError("allocation deadline")

    def terminate(sig=signal.SIGTERM):
        nonlocal active
        if active is not None and active.poll() is None:
            try:
                os.killpg(active.pid, sig)
                active.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(active.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                active.wait(timeout=10)
            except ProcessLookupError:
                pass

    def signal_exit(signum, _):
        terminate()
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, signal_exit)
    signal.signal(signal.SIGINT, signal_exit)

    def run(command, log, seconds, extra=None, training=False, allowed=(0,)):
        nonlocal active, child_exit, subprocess_returncode, timeout_seconds, interrupted_at
        stopped()
        began = time.time(); end = min(began + seconds, deadline - 60)
        env = dict(os.environ); env.update(extra or {})
        lines = queue.Queue()
        child_exit = None  # Never report a preceding preparation child's exit for this invocation.
        active = subprocess.Popen(command, cwd=repo, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        process = active
        def pump():
            try:
                # Keep original CR/LF endings and tqdm text; no universal-newline rewrite.
                with io.TextIOWrapper(process.stdout, encoding="utf-8", errors="replace", newline="") as stream:
                    for line in stream:
                        lines.put(line)
            finally:
                lines.put(None)
        reader = threading.Thread(target=pump, daemon=True); reader.start()
        done, suppressed, progress, losses, kill_sent = False, 0, set(), [], False
        loss_display_strings = []
        with (worker / log).open("x") as output:
            try:
                while not done or process.poll() is None:
                    stopped()
                    if time.time() >= end:
                        if training and kill_sent and not interrupted_at.get("escalated_to_sigkill"):
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            interrupted_at["escalated_to_sigkill"] = True
                            end = min(deadline - 30, time.time() + 10)
                        else:
                            timeout_seconds = end - began
                            raise TimeoutError("phase timeout")
                    try:
                        line = lines.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if line is None:
                        done = True
                        continue
                    if training:
                        # Preserve original numeric loss dictionaries for check_resume.py.
                        # Suppress arbitrary library/API exception text and all secret values.
                        match = re.search(r"\{'loss': [^}]*\}", line)
                        if match:
                            row, display_string = numeric_training_row(match[0])
                            keys = ("loss", "grad_norm", "learning_rate", "epoch", "total_flos",
                                    "samples_seen", "samples_seen_session", "num_input_tokens_seen")
                            safe = {k: row[k] for k in keys if k in row and isinstance(row[k], (int, float))}
                            losses.append(safe)
                            loss_display_strings.append(display_string)
                            output.write(match[0] + "\n")  # Original validated dictionary text, not reconstructed.
                        plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line)
                        bar = re.fullmatch(r"\s*\d{1,3}%\|[ 0-9#\u2580-\u259f.]*\|\s*(\d+)\s*/\s*22667\s*"
                                           r"\[[0-9:?,<. +\-]*(?:it/s|s/it)\]\s*", plain)
                        observed = [int(bar[1])] if bar else []
                        if bar:
                            progress.update(observed)
                            output.write(line)  # Original validated tqdm line, including CR/ANSI bytes as decoded.
                        if not match and not observed:
                            suppressed += 1
                        output.flush()
                        if mode == "resumed-kill" and not kill_sent and len(losses) >= 30 and progress:
                            last = max(progress)
                            if last >= 200:
                                raise RuntimeError("missed prescribed kill window; preserve outputs")
                            if last >= 130:
                                if process.poll() is not None:
                                    raise RuntimeError("process exited before the prescribed kill")
                                interrupted_at = {"status": "signal_sent", "job_id": job,
                                                  "child_pid": process.pid, "process_group": os.getpgid(process.pid),
                                                  "signal": "SIGTERM", "observed_progress_step": last,
                                                  "numeric_loss_records": len(losses), "loaded_checkpoint_step": loaded,
                                                  "observed_at_epoch": time.time()}
                                if interrupted_at["process_group"] != process.pid:
                                    raise RuntimeError("child process group identity mismatch")
                                write(worker / "kill-request.json", interrupted_at)
                                os.killpg(process.pid, signal.SIGTERM)
                                kill_sent = True
                                end = min(end, time.time() + 20)
                    else:
                        # Runtime/data staging and original comparison are unauthenticated;
                        # nevertheless redact URLs and credential-like assignments.
                        line = re.sub(r"https?://\S+", "[REDACTED_URL]", line)
                        line = re.sub(r"(?i)(?:authorization|[a-z_]*(?:token|api_key|secret))\s*[=:]\s*\S+", "[REDACTED]", line)
                        output.write(line); output.flush()
                child_exit = process.wait(timeout=5)
                if not training:
                    output.write(f"child_exit_code={child_exit} suppressed_lines={suppressed}\n")
            finally:
                terminate()
        if training and kill_sent:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                pass
            else:
                os.killpg(process.pid, signal.SIGKILL)
                interrupted_at["escalated_to_sigkill"] = True
        active = None
        if training:
            if mode == "resumed-kill":
                if not kill_sent or child_exit == 0:
                    raise RuntimeError("no witnessed nonzero process-group termination")
            elif child_exit not in allowed:
                subprocess_returncode = child_exit
                raise RuntimeError("training launcher failed")
            record = {"status": "observed", "loaded_step": loaded, "target_step": target,
                      "first_logged_step": loaded + 1 if losses else None,
                      "first_progress_update": min((s for s in progress if s > loaded), default=None),
                      "loss_records": losses, "progress_steps": sorted(progress),
                      "loss_display_strings": loss_display_strings,
                      "child_exit_code": child_exit, "intentional_kill": kill_sent,
                      "suppressed_unstructured_lines": suppressed,
                      "log_policy": "finite numeric values/display strings validated; original dictionaries and tqdm retained verbatim"}
            write(worker / "training-trace.json", record)
            return record
        if child_exit not in allowed:
            subprocess_returncode = child_exit
            raise RuntimeError("preparation/checker child failed")
        return child_exit

    def freeze():
        nonlocal phase
        previous = phase
        phase = "git_head"
        current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=20).strip()
        if head is not None and current != head:
            raise RuntimeError("launch HEAD changed")
        phase = "git_core"
        subprocess.run(["git", "diff", "--exit-code", "--quiet", CORE, "HEAD", "--", ".", ":!experiments",
                        ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"], cwd=repo, timeout=30, check=True)
        phase = "git_clean"
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo, text=True, timeout=30).strip():
            raise RuntimeError("launch checkout is not clean")
        phase = "runtime_lock"
        if sha(repo / "uv.lock") != LOCK or os.environ["VLM_RUNTIME_SHA256"] != RUNTIME_SHA:
            raise RuntimeError("runtime lock/archive mismatch")
        phase = previous
        return current

    def artifact(completion, parent, name):
        path = parent / name
        if completion.get("artifact_sha256", {}).get(name) != sha(path):
            raise RuntimeError("prior artifact hash mismatch")
        return read(path)

    def prior(prior_mode, expected_status="passed"):
        prior_attempt = "smoke4-" + prior_mode + "-a02"
        path = root / prior_attempt / "worker/completion.json"
        value = read(path)
        submitted = read(path.parent.parent / "submission.json")
        if (value.get("schema") != "small-vlm-merlin-smoke4/v1" or value.get("status") != expected_status
                or value.get("exit_code") != 0 or value.get("mode") != prior_mode
                or value.get("approved_commit") != CORE or value.get("launch_commit") != head
                or value.get("runtime_sha256") != RUNTIME_SHA or value.get("attempt") != prior_attempt
                or not re.fullmatch(r"[0-9a-f]{16}", str(value.get("job_id", "")))
                or submitted.get("job_id") != value["job_id"] or submitted.get("attempt") != prior_attempt
                or submitted.get("launch_commit") != head
                or submitted.get("manifest_sha256") != sha(setup / f"merlin-smoke4-{prior_mode}.yaml")):
            raise RuntimeError("actual prior invocation has not completed its required protocol")
        start = artifact(value, path.parent, "start.json")
        result = artifact(value, path.parent, "training-result.json")
        if start.get("source_sha256") != sources or start.get("shape", {}).get("gpus") != 4:
            raise RuntimeError("prior frozen sources or allocation shape mismatch")
        return path, value, result

    def checkpoint(step, check_hashes=None):
        path = out / f"checkpoint-{step}"
        state, marker = read(path / "trainer_state.json"), read(path / "checkpoint_complete.json")
        rows = [row for row in state.get("log_history", []) if "loss" in row]
        if (state.get("global_step") != step or marker != {"global_step": step, "world_size": 4}
                or [r.get("step") for r in rows] != list(range(1, step + 1))
                or any(not math.isfinite(float(r[k])) for r in rows for k in ("loss", "grad_norm"))):
            raise RuntimeError("checkpoint step/ranks/history is incomplete")
        hashes = files(path)
        if check_hashes is not None and hashes != check_hashes:
            raise RuntimeError("resume checkpoint bytes changed")
        return path, state, hashes

    try:
        receipt_path = worker.parent / "submission.json"
        until = time.time() + 60
        while not receipt_path.is_file() and time.time() < until:
            stopped(); time.sleep(1)
        receipt = read(receipt_path); job = str(receipt.get("job_id", ""))
        if (not re.fullmatch(r"[0-9a-f]{16}", job) or receipt.get("attempt") != attempt
                or receipt.get("manifest_sha256") != sha(setup / f"merlin-smoke4-{mode}.yaml")):
            raise RuntimeError("actual native identity mismatch")
        head = freeze()
        if receipt.get("launch_commit") != head or os.environ.get("VLM_MERLIN_JOB_ID", job) != job:
            raise RuntimeError("submitted native ID/HEAD mismatch")
        for key, value in os.environ.items():
            if value and (key.startswith("SLURM_") or key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")):
                raise RuntimeError("unexpected inherited allocation/rank metadata")
        if os.environ.get("ARNOLD_ID") != "0" or os.environ.get("ARNOLD_WORKER_NUM") != "1":
            raise RuntimeError("actual native worker metadata is not one node")
        ips = subprocess.check_output(["hostname", "-I"], text=True, timeout=10).split()
        if (socket.gethostname().split(".")[0] in ("n124-174-050", "n124-173-212")
                or set(ips) & {"10.124.174.50", "10.124.173.212"}):
            raise RuntimeError("known faulty assigned node/IP")
        os.environ.update(VLM_JOB_ID=job, VLM_MERLIN_JOB_ID=job, SLURM_JOB_ID=job)
        local = Path("/tmp/small-vlm-seed-jobs") / job / attempt
        caches = {name: str(local / suffix) for name, suffix in
                  (("TORCH_EXTENSIONS_DIR", "torch-extensions"), ("TRITON_CACHE_DIR", "triton"),
                   ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "cuda"),
                   ("XDG_CACHE_HOME", "cache"), ("TMPDIR", "tmp"), ("MSC_CACHE_DIR", "msc"))}
        for value in caches.values(): Path(value).mkdir(parents=True, exist_ok=True)
        os.environ.update(caches, TMP=caches["TMPDIR"], TEMP=caches["TMPDIR"])
        sources = {str(p.relative_to(repo)): sha(p) for p in setup.iterdir() if p.is_file()}
        for name in ("uv.lock", "devtools/train_precision_control.slurm", "devtools/train_precision_control.py",
                     "devtools/clusters/merlin.sh", f"experiments/{EXPERIMENT}/check_resume.py"):
            sources[name] = sha(repo / name)
        write(worker / "start.json", {"schema": "small-vlm-merlin-smoke4/v1", "job_id": job, "attempt": attempt,
              "mode": mode, "approved_commit": CORE, "launch_commit": head, "runtime_sha256": RUNTIME_SHA,
              "source_sha256": sources, "run_root": str(run_root), "output": str(out), "started_epoch": started,
              "deadline_epoch": deadline, "local_cache_paths": caches, "host": socket.gethostname(),
              "shape": {"nodes": 1, "gpus": 4, "cpus": 32, "memory_mib": 512000},
              "training": {"launcher": "devtools/train_precision_control.slurm", "arguments": ["control", "fp32", original_mode],
                           "seed": 42, "nproc": 4, "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
                           "schedule_horizon": 22667, "segment_steps": segment, "resume": resume},
              "launcher_job_id_mapping": {"SLURM_JOB_ID": job, "scheduler_is_slurm": False},
              "limits_seconds": {"runtime": 900, "local_staging_including_lock": 7200, "training": train_seconds, "outer": outer}})
        phase = "prior_gate"
        gate_path = root / "prelaunch-gate.json"; gate = read(gate_path)
        expected = {"schema": "small-vlm-merlin-smoke4-prelaunch/v1", "status": "passed", "approved_commit": CORE,
                    "launch_commit": head, "runtime_sha256": RUNTIME_SHA, "output_root": str(run_root),
                    "data_receipt_sha256": sha(os.environ["VLM_DATA_RECEIPT"])}
        if any(gate.get(k) != v for k, v in expected.items()):
            raise RuntimeError("root prelaunch gate absent or mismatched")
        # User-authorized parallel smokes depend on Smoke1 setup/prelaunch checks,
        # not its later 300-step run, 100-image evaluation, collection or uploads.
        setup_ref = gate["smoke1_setup_gate"]
        setup_gate_path = Path(setup_ref["path"])
        setup_gate = read(setup_gate_path)
        if (not setup_gate_path.is_absolute() or sha(setup_gate_path) != setup_ref["sha256"]
                or setup_gate.get("schema") != "small-vlm-merlin-smoke1-prelaunch/v1"
                or setup_gate.get("status") != "passed" or setup_gate.get("approved_commit") != RUNTIME_CORE
                or setup_gate.get("runtime_sha256") != RUNTIME_SHA):
            raise RuntimeError("actual Smoke1 setup/prelaunch gate is missing or changed")
        checked = {}
        for name, schema, expected_attempt in (
                ("smoke1_precheck", "small-vlm-merlin-train-precheck/v1", "train-precheck-local-a02"),
                ("smoke1_four_image_eval", "small-vlm-merlin-four-image-eval/v1", "four-image-eval-a02"),
                ("smoke1_four_image_judge", "small-vlm-merlin-four-image-judge/v1", "four-image-judge-a02")):
            item = gate[name]; path = Path(item["path"]); completed = read(path)
            if (not path.is_absolute() or sha(path) != item["sha256"] or completed.get("schema") != schema
                    or completed.get("status") != "passed" or completed.get("exit_code") != 0
                    or completed.get("scheduler") != "merlin/arnold" or completed.get("attempt") != expected_attempt
                    or completed.get("approved_commit") != RUNTIME_CORE
                    or completed.get("paths", {}).get("VLM_RUNTIME_SHA256") != RUNTIME_SHA
                    or not re.fullmatch(r"[0-9a-f]{16}", str(completed.get("job_id", "")))):
                raise RuntimeError("actual Smoke1 four-step/four-image completion is missing")
            result_name = "training-result.json" if name == "smoke1_precheck" else "result.json"
            result = artifact(completed, path.parent, result_name)
            checked[name] = (path, completed, result, result_name)
        train_path, train, train_result, _ = checked["smoke1_precheck"]
        expected_training = {"launcher": "devtools/train_precision_control.slurm",
                             "arguments": ["control", "fp32", "smoke"], "nproc": 4,
                             "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
                             "schedule_horizon": 22667, "stop_after_updates": 4}
        checkpoint4 = scratch / "runs/2026-10-14-seed-onboarding-smoke-smoke-a02/control/fp32/smoke/checkpoint-4"
        if (train.get("training") != expected_training or train_result.get("status") != "completed"
                or train_result.get("global_step") != 4 or train_result.get("checkpoint") != str(checkpoint4)
                or read(checkpoint4 / "trainer_state.json").get("global_step") != 4
                or read(checkpoint4 / "checkpoint_complete.json") != {"global_step": 4, "world_size": 4}
                or setup_gate.get("train_completion_sha256") != sha(train_path)):
            raise RuntimeError("Smoke1 setup did not complete its approved four-rank/four-step check")
        for name in ("uv.lock", "devtools/train_precision_control.slurm", "devtools/train_precision_control.py", "devtools/clusters/merlin.sh"):
            if train.get("source_sha256", {}).get(name) != sha(repo / name):
                raise RuntimeError("Smoke1 setup core/profile source mismatch")
        local_data = artifact(train, train_path.parent, "data-stage.json")
        artifact(train, train_path.parent, "data-files.json")
        if (local_data.get("status") != "verified" or local_data.get("file_count") != 2116
                or local_data.get("destination") != os.environ["VLM_RECAP_WDS"]
                or local_data.get("download_completion_sha256") != sha(os.environ["VLM_DATA_RECEIPT"])
                or local_data.get("data_files_sha256") != sha(train_path.parent / "data-files.json")):
            raise RuntimeError("Smoke1 setup did not use this verified complete local corpus")
        eval_root = scratch / "runs/2026-10-14-seed-onboarding-smoke-smoke-a02/eval"
        for kind in ("eval", "judge"):
            path, completed, result, _ = checked["smoke1_four_image_" + kind]
            predecessor = artifact(completed, path.parent, "prior-gate.json")
            output_dir = eval_root if kind == "eval" else eval_root / "judge"
            if (completed.get("kind") != kind or completed.get("limit") != 4
                    or completed.get("checkpoint") != str(checkpoint4) or result.get("status") != "passed"
                    or result.get("kind") != kind or result.get("limit") != 4
                    or result.get("checkpoint") != str(checkpoint4) or result.get("output_dir") != str(output_dir)
                    or predecessor.get("status") != "passed" or predecessor.get("training_job_id") != train["job_id"]
                    or predecessor.get("training_completion_sha256") != sha(train_path)):
                raise RuntimeError("Smoke1 four-image check does not bind this four-step checkpoint")
            if kind == "eval" and (result.get("coco_rows") != 4 or result.get("caption_count") != 4):
                raise RuntimeError("Smoke1 setup evaluation lacks four completed images")
            if kind == "judge" and (result.get("judged_images") != 4 or result.get("checklist_items", 0) <= 0
                    or predecessor.get("eval_job_id") != checked["smoke1_four_image_eval"][1]["job_id"]
                    or predecessor.get("eval_completion_sha256") != sha(checked["smoke1_four_image_eval"][0])):
                raise RuntimeError("Smoke1 setup judge does not bind the same four-image evaluation")
            if not result.get("output_sha256"):
                raise RuntimeError("Smoke1 setup output hashes missing")
            for filename, expected_hash in result["output_sha256"].items():
                if Path(filename).name != filename or sha(output_dir / filename) != expected_hash:
                    raise RuntimeError("Smoke1 setup output changed")
        setup_checks = setup_gate.get("checks", {})
        mapping = {"data_choice": (train_path, train, "data-stage.json"),
                   "four_image_eval": checked["smoke1_four_image_eval"],
                   "four_image_judge": checked["smoke1_four_image_judge"]}
        for name in ("data_choice", "four_image_eval", "four_image_judge", "approval_sync"):
            item = setup_checks.get(name, {})
            if item.get("status") != "passed" or not item.get("evidence"):
                raise RuntimeError("Smoke1 setup gate lacks actual reviewed evidence")
            bound = {}
            for evidence in item["evidence"]:
                p = Path(evidence["path"])
                if not p.is_absolute() or sha(p) != evidence["sha256"]:
                    raise RuntimeError("Smoke1 setup evidence hash mismatch")
                bound[str(p)] = evidence["sha256"]
            if name in mapping:
                value = mapping[name]; p, completed, result_name = value[0], value[1], value[-1]
                if (item.get("launch_id") != completed["job_id"] or bound.get(str(p)) != sha(p)
                        or bound.get(str(p.parent / result_name)) != sha(p.parent / result_name)):
                    raise RuntimeError("Smoke1 setup gate does not bind the actual native result")
        choice = setup_checks["data_choice"]
        if (choice.get("route") != "nas-to-node-local" or choice.get("source") != os.environ["VLM_NAS_RECAP"]
                or choice.get("destination") != os.environ["VLM_RECAP_WDS"]
                or choice.get("download_completion_sha256") != sha(os.environ["VLM_DATA_RECEIPT"])):
            raise RuntimeError("Smoke1 setup data choice mismatch")
        recorded = re.search(r"^commit: *([0-9a-f]{40}) *$", (repo / "experiments" / EXPERIMENT / "README.md").read_text(), re.M)
        approval = gate["approval_sync"]
        if (approval.get("status") != "passed" or not approval.get("evidence")
                or not recorded or approval.get("recorded_commit") != recorded[1]):
            raise RuntimeError("PR43 approval does not match the frozen spec")
        for evidence in approval["evidence"]:
            if not Path(evidence["path"]).is_absolute() or sha(evidence["path"]) != evidence["sha256"]:
                raise RuntimeError("PR43 approval evidence changed")
        dependencies = []
        if mode == "resume-second": dependencies.append("resume-first")
        elif mode not in ("resume-first",): dependencies.append("resume-second")
        if mode in ("resumed-kill", "resumed-final"): dependencies.append("resumed-first")
        if mode == "resumed-final": dependencies += ["resumed-kill", "straight"]
        prior_results, prior_hashes = {}, {}
        for previous in dependencies:
            p, completed, result = prior(previous, "killed_as_requested" if previous == "resumed-kill" else "passed")
            prior_results[previous] = result; prior_hashes[previous] = sha(p)
        if mode not in ("resume-first", "resume-second"):
            if (prior_results["resume-second"].get("global_step") != 8
                    or prior_results["resume-second"].get("first_logged_step") != 5):
                raise RuntimeError("own four-rank resume-check has not resumed at step 5")
        if resume:
            predecessor = prior_results["resume-first" if mode == "resume-second" else "resumed-first"]
            if predecessor.get("global_step") != loaded or predecessor.get("checkpoint") != str(out / f"checkpoint-{loaded}"):
                raise RuntimeError("resume predecessor checkpoint mismatch")
            checkpoint(loaded, predecessor["checkpoint_files_sha256"])
            if any(p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()
                   and int(p.name.removeprefix("checkpoint-")) > loaded for p in out.glob("checkpoint-*")):
                raise RuntimeError("later checkpoint exists; preserve and refuse rather than delete")
            if (out / ".skip_energon_restore_once").exists():
                raise RuntimeError("loader restore bypass is forbidden")
        elif out.exists():
            raise RuntimeError("fresh invocation output already exists; preserve failed attempt")
        token = Path(os.environ["VLM_OP_TOKEN_FILE"])
        if not token.is_file() or stat.S_IMODE(token.stat().st_mode) != 0o600 or token.resolve().is_relative_to(repo.resolve()):
            raise RuntimeError("external mode-600 token file required")
        if any(os.environ.get(k) for k in ("OP_SERVICE_ACCOUNT_TOKEN", "WANDB_API_KEY", "_VLM_SECRETS_LOADED", "VLM_ENV_FILE", "VLM_OP_ENV_FILE")):
            raise RuntimeError("secret loader overrides are not allowed")
        write(worker / "prelaunch-gate.json", {**gate, "gate_sha256": sha(gate_path), "prior_completion_sha256": prior_hashes})
        phase = "local_preparation"
        # Two four-GPU jobs can share one eight-GPU host. Serialize only the shared
        # local runtime/data copy; waiting counts against the same staging budget.
        stage_end = min(deadline - train_seconds - 180, time.time() + 7200)
        with Path("/tmp/small-vlm-seed-runtime-data.lock").open("a") as lock:
            while True:
                stopped()
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    if time.time() >= stage_end: raise TimeoutError("node-local staging lock deadline")
                    time.sleep(1)
            run(["/usr/bin/python3", str(setup / "runtime_stage.py"), "stage"], "runtime-stage.log",
                min(900, max(1, stage_end - time.time())), {"VLM_APPROVED_COMMIT": RUNTIME_CORE})
            phase = "hardware"
            run([str(Path(os.environ["VLM_VENV"]) / "bin/python"), str(setup / "worker_precheck.py"), "hardware"], "hardware.log", 120)
            phase = "local_data"
            run(["/usr/bin/python3", str(setup / "stage_local_dataset.py"), "stage"], "data-stage.log",
                max(1, stage_end - time.time()))
        phase = "inputs"
        run(["/usr/bin/python3", str(setup / "worker_precheck.py"), "inputs"], "inputs.log", 600)
        freeze()
        if any(sha(repo / name) != value for name, value in sources.items()):
            raise RuntimeError("frozen source changed during staging")
        if resume:
            # Preserve metadata that the unchanged launcher rewrites on resumption.
            archive = worker / "prior-run-metadata"; archive.mkdir()
            for p in out.iterdir():
                if p.is_file(): shutil.copy2(p, archive / p.name)
                elif p.name == "hydra": shutil.copytree(p, archive / p.name)
        phase = "training"
        trace = run(["bash", str(setup / "merlin_smoke4.sh"), "--train"], "original-training.log", train_seconds, training=True)
        if mode == "resumed-kill":
            if interrupted_at is None or not 130 <= interrupted_at["observed_progress_step"] < 200:
                raise RuntimeError("kill lacked the required observed window")
            checkpoint(100, prior_results["resumed-first"]["checkpoint_files_sha256"])
            if any(p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()
                   and int(p.name.removeprefix("checkpoint-")) > 100 for p in out.glob("checkpoint-*")):
                raise RuntimeError("killed segment unexpectedly saved a later checkpoint")
            if trace["first_progress_update"] != 101 or trace["first_logged_step"] != 101:
                raise RuntimeError("killed invocation did not visibly restart at step 101")
            result = {"status": "killed_as_requested", "global_step": 100,
                      "checkpoint": str(out / "checkpoint-100"), "kill": interrupted_at,
                      "checkpoint_files_sha256": prior_results["resumed-first"]["checkpoint_files_sha256"]}
        else:
            phase = "checkpoint"
            ckpt, state, hashes = checkpoint(target)
            if (len(trace["loss_records"]) != target - loaded or trace["first_progress_update"] != loaded + 1
                    or any(not console_loss_matches(trace["loss_records"][i]["loss"], row["loss"],
                                                    trace["loss_display_strings"][i]) for i, row in enumerate(
                        [r for r in state["log_history"] if "loss" in r and loaded < r["step"] <= target]))):
                raise RuntimeError("original log did not begin at the expected resumed optimizer step")
            result = {"status": "completed", "global_step": target, "world_size": 4,
                      "checkpoint": str(ckpt), "checkpoint_files_sha256": hashes,
                      "first_logged_step": loaded + 1, "first_progress_update": trace["first_progress_update"]}
        write(worker / "training-result.json", result)
        if mode == "resumed-final":
            phase = "resume_comparison"
            killed_log = root / "smoke4-resumed-kill-a02/worker/original-training.log"
            straight_state = run_root / "straight/control/fp32/full/checkpoint-200/trainer_state.json"
            killed_completion = killed_log.parent / "completion.json"
            if (sha(killed_completion) != prior_hashes["resumed-kill"]
                    or sha(killed_log) != read(killed_completion).get("artifact_sha256", {}).get(killed_log.name)
                    or sha(straight_state) != prior_results["straight"].get("checkpoint_files_sha256", {}).get("trainer_state.json")
                    or sha(out / "checkpoint-200/trainer_state.json") != result["checkpoint_files_sha256"]["trainer_state.json"]):
                raise RuntimeError("original comparison inputs changed after predecessor completion")
            write(worker / "comparison-inputs.json", {"killed_log": str(killed_log), "killed_log_sha256": sha(killed_log),
                  "killed_completion_sha256": sha(killed_completion), "straight_state": str(straight_state),
                  "straight_state_sha256": sha(straight_state), "resumed_state_sha256": sha(out / "checkpoint-200/trainer_state.json")})
            run(["/usr/bin/python3", str(repo / "experiments" / EXPERIMENT / "check_resume.py"),
                 str(straight_state), str(out / "checkpoint-200/trainer_state.json"), "--resume-step", "100",
                 "--killed-log", str(killed_log), "--out", str(worker / "resume.json")], "resume-check.log", 120)
            if read(worker / "resume.json").get("pass") is not True:
                raise RuntimeError("original resume comparison did not pass")
        phase, code = "completed", 0
    except BaseException as error:
        error_class = type(error).__name__
        if isinstance(error, subprocess.CalledProcessError): subprocess_returncode = error.returncode
        if isinstance(error, subprocess.TimeoutExpired): timeout_seconds = error.timeout
        code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 2
        print("native-smoke4-failed: " + error_class + " phase=" + phase, flush=True)
    finally:
        terminate()
        record = {"schema": "small-vlm-merlin-smoke4/v1", "scheduler": "merlin/arnold", "job_id": job,
                  "attempt": attempt, "mode": mode, "approved_commit": CORE, "launch_commit": head,
                  "runtime_core": RUNTIME_CORE, "runtime_sha256": RUNTIME_SHA,
                  "status": "killed_as_requested" if code == 0 and mode == "resumed-kill" else "passed" if code == 0 else "failed",
                  "exit_code": code, "child_exit_code": child_exit, "phase": phase, "ended_epoch": time.time(),
                  "error_class": error_class, "subprocess_returncode": subprocess_returncode, "timeout_seconds": timeout_seconds,
                  "artifact_sha256": {str(p.relative_to(worker)): sha(p) for p in worker.rglob("*") if p.is_file()}}
        write(worker / "completion.json", record)
        print("native-smoke4-receipt: " + json.dumps(record, sort_keys=True), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
