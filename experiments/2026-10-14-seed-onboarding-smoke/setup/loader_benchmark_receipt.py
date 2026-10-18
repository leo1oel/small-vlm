#!/usr/bin/env python3
"""Stdlib-only receipts and observation of the unchanged CPU loader benchmark."""

import hashlib
import json
import math
import os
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
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(8 << 20), b""):
            value.update(part)
    return value.hexdigest()


def paths():
    repo = Path(os.environ["REPO"])
    return (
        repo,
        repo / "experiments/2026-10-14-seed-onboarding-smoke/setup",
        Path(os.environ["VLM_SMOKE_DIR"]),
    )


def write(name, value):
    with (paths()[2] / name).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def job_id():
    receipt = json.loads(Path(os.environ["VLM_SUBMISSION_RECEIPT"]).read_text())
    job = str(receipt.get("job_id", ""))
    if not re.fullmatch(r"[0-9a-f]{16}", job):
        raise ValueError("submission receipt lacks an actual Merlin job_id")
    if receipt.get("attempt") != os.environ["VLM_SMOKE_ATTEMPT"]:
        raise ValueError("submission attempt mismatch")
    if receipt.get("manifest_sha256") != digest(paths()[1] / "merlin-loader-benchmark.yaml"):
        raise ValueError("submitted manifest hash mismatch")
    if os.environ.get("VLM_MERLIN_JOB_ID", job) not in ("", job):
        raise ValueError("inherited native job id mismatch")
    return job


def gate():
    repo, _, _ = paths()
    path = Path(os.environ["VLM_EGRESS_COMPLETION"])
    prior = json.loads(path.read_text())
    if (
        prior.get("scheduler") != "merlin/arnold"
        or prior.get("status") != "completed"
        or prior.get("exit_code") != 0
        or prior.get("attempt") != "egress-a01"
        or not re.fullmatch(r"[0-9a-f]{16}", str(prior.get("job_id", "")))
        or prior.get("approved_commit") != os.environ["VLM_APPROVED_COMMIT"]
    ):
        raise ValueError("actual preceding egress job did not complete on the approved core")
    expected_sources = [
        "devtools/check_egress.slurm",
        "devtools/fetch_azure_assets.py",
        "devtools/cluster_env.sh",
        "devtools/secrets.sh",
        "devtools/clusters/merlin.sh",
    ]
    expected_sources += [
        "experiments/2026-10-14-seed-onboarding-smoke/setup/" + name
        for name in ("merlin-egress.yaml", "merlin_egress.sh", "merlin_egress_probe.py")
    ]
    for name in expected_sources:
        if prior.get("source_sha256", {}).get(name) != digest(repo / name):
            raise ValueError("preceding egress source hash mismatch: " + name)
    for name in ("reachability.json", "bandwidth.json"):
        if prior.get("artifact_sha256", {}).get(name) != digest(path.parent / name):
            raise ValueError("preceding egress artifact hash mismatch: " + name)
    result = json.loads((path.parent / "bandwidth.json").read_text())
    rate = result.get("aggregate_gbit_per_second")
    elapsed = result.get("elapsed_seconds")
    ranges = result.get("ranges", [])
    if (
        result.get("all_ranges_completed") is not True
        or result.get("parallel_ranges") != 4
        or result.get("requested_bytes") != 268435456
        or result.get("received_bytes") != 268435456
        or len(ranges) != 4
        or result.get("job_id") != prior["job_id"]
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(elapsed)
        or elapsed <= 0
        or not isinstance(rate, (int, float))
        or not math.isfinite(rate)
        or rate < 0.5
        or not math.isclose(rate, 268435456 * 8 / elapsed / 1e9, rel_tol=1e-9)
        or {row.get("index") for row in ranges} != {0, 1, 2, 3}
        or any(
            row.get("status") != "completed"
            or row.get("http_status") != 206
            or row.get("received_bytes") != 67108864
            or row.get("requested_bytes") != 67108864
            or row.get("start") != row["index"] * 67108864
            or row.get("end") != (row["index"] + 1) * 67108864 - 1
            for row in ranges
        )
    ):
        raise ValueError("Azure egress did not complete four ranges at >=0.5 Gbit/s")
    token = Path(os.environ["VLM_OP_TOKEN_FILE"])
    if (
        token.resolve().is_relative_to(repo.resolve())
        or stat.S_IMODE(token.stat().st_mode) != 0o600
    ):
        raise ValueError("runner token must be outside checkout with mode 600")
    if not os.access(os.environ["VLM_OP"], os.X_OK):
        raise ValueError("public op executable is missing")
    write(
        "egress-gate.json",
        {
            "status": "passed",
            "job_id": prior["job_id"],
            "approved_commit": prior["approved_commit"],
            "completion_sha256": digest(path),
            "bandwidth_sha256": digest(path.parent / "bandwidth.json"),
            "aggregate_gbit_per_second": rate,
            "minimum_gbit_per_second": 0.5,
            "scope": "Short prior same-queue transfer, not this worker's loader throughput.",
        },
    )


def base():
    repo, setup, _ = paths()
    sources = [
        "uv.lock",
        "devtools/benchmark_data_loader.slurm",
        "devtools/benchmark_data_loader.py",
        "devtools/cluster_env.sh",
        "devtools/secrets.sh",
        "devtools/clusters/merlin.sh",
        "src/vlm/data/msc_config_wds.yaml",
    ]
    sources += [
        str((setup / name).relative_to(repo))
        for name in (
            "merlin-loader-benchmark.yaml",
            "merlin_loader_benchmark.sh",
            "loader_benchmark_receipt.py",
            "gpu_compute_smoke.py",
        )
    ]
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    ).stdout.strip()
    return {
        "schema": "small-vlm-merlin-loader-benchmark/v1",
        "scheduler": "merlin/arnold",
        "job_id": os.environ.get("VLM_JOB_ID") or None,
        "native_ids": {
            key: os.environ.get(key)
            for key in ("ARNOLD_ID", "ARNOLD_TRIAL_ID", "ARNOLD_WORKER_NUM")
        },
        "attempt": os.environ["VLM_SMOKE_ATTEMPT"],
        "host": socket.gethostname(),
        "approved_commit": os.environ["VLM_APPROVED_COMMIT"],
        "checkout_commit": commit,
        "started_at_utc": os.environ["VLM_SMOKE_STARTED_AT"],
        "requested_resources": {"nodes": 1, "gpus": 0, "cpus": 8, "memory_mib": 65536},
        "benchmark": {
            "ranks": 1,
            "world_size": 4,
            "duration": 600,
            "warmup": 240,
            "interval": 30,
            "config": os.environ["CONFIG"],
        },
        "deadlines_seconds": {"runtime_staging": 900, "original_launcher": 1800, "outer": 3000},
        "paths": {
            key: os.environ.get(key)
            for key in (
                "REPO",
                "VLM_VENV",
                "VLM_RUNTIME_SHA256",
                "VLM_RUNTIME_ARCHIVE",
                "VLM_SUBMISSION_RECEIPT",
                "VLM_EGRESS_COMPLETION",
                "MSC_CACHE_DIR",
                "MSC_CONFIG",
            )
        },
        "source_sha256": {name: digest(repo / name) for name in sources},
        "auto_retry": False,
        "experiment_result": False,
    }


def start():
    cache = Path(os.environ["MSC_CACHE_DIR"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir(mode=0o700)  # The measured run starts with its own empty cache.
    free = shutil.disk_usage(cache).free
    if free < 50_000_000_000:
        raise ValueError("MSC cache filesystem needs at least 50 GB free")
    result = base()
    result["cache"] = {
        "initial_free_bytes": free,
        "fresh_empty_directory": True,
        "line_size": "8M",
        "configured_limit": "20G",
        "known_observed_10min_usage_gb": [35, 44],
    }
    write("start.json", result)


def sanitize(line):
    # URLs and Azure connection strings can occur in exception text. Never retain
    # signed queries or credential assignments, even in a failed worker's log.
    line = re.sub(r"(https?://[^\s?\"'<>]+)\?[^\s\"'<>]+", r"\1?[REDACTED]", line)
    return re.sub(
        r"(?i)((?:sig|AccountKey|SharedAccessSignature|AZURE_SAS_TOKEN|OP_SERVICE_ACCOUNT_TOKEN)\s*[=:]\s*)[^\s,;\"']+",
        r"\1[REDACTED]",
        line,
    )


def cache_usage(elapsed):
    cache = Path(os.environ["MSC_CACHE_DIR"])
    result = {
        "launcher_elapsed_seconds": round(elapsed, 3),
        "free_bytes": shutil.disk_usage(cache).free,
    }
    try:
        probe = subprocess.run(
            ["du", "-s", "-B1", "--", str(cache)], capture_output=True, text=True, timeout=15
        )
        result.update(
            du_exit_code=probe.returncode,
            allocated_bytes=int(probe.stdout.split()[0]) if probe.returncode == 0 else None,
        )
    except (subprocess.TimeoutExpired, ValueError, IndexError):
        result.update(du_exit_code=None, allocated_bytes=None)
    return result


def assess(records, code):
    values = [item["record"] for item in records]
    configs = [row for row in values if "num_workers_per_rank" in row]
    finals = [row for row in values if "overall" in row]
    steadies = [row["steady_state"] for row in values if "steady_state" in row]
    errors = []
    if code != 0:
        errors.append("launcher_nonzero")
    if len(configs) != 1 or any(
        configs[0].get(key) != value
        for key, value in (
            ("ranks", 1),
            ("world_size", 4),
            ("num_workers_per_rank", 8),
            ("wds_path", "yiming/encoder-recap-clean-v1"),
        )
    ):
        errors.append("missing_or_wrong_loader_shape")
    overall = finals[-1].get("overall") if finals else None
    exits = finals[-1].get("exit_codes") if finals else None
    steady = steadies[-1] if steadies else None
    if len(finals) != 1 or exits != [0] or any(type(value) is not int for value in (exits or [])):
        errors.append("missing_or_failed_rank_exit_codes")
    if len(steadies) != 1:
        errors.append("missing_or_duplicate_steady_state")
    for name, value, minimum in (("overall", overall, 599), ("steady_state", steady, 359)):
        if not isinstance(value, dict) or any(
            not isinstance(value.get(key), (int, float))
            or not math.isfinite(value[key])
            or value[key] <= 0
            for key in ("seconds", "samples_per_s", "tokens_per_s")
        ):
            errors.append(name + "_missing_or_invalid_rates")
        elif value["seconds"] < minimum:
            errors.append(name + "_measurement_too_short")
    first = next(
        (
            item
            for item in records
            if "t" in item["record"] and item["record"].get("samples_per_s", 0) > 0
        ),
        None,
    )
    if first is None:
        errors.append("no_observed_samples")
    config_event = next(
        (item for item in records if "num_workers_per_rank" in item["record"]), None
    )
    result = {
        "status": "measured" if not errors else "failed",
        "validation_errors": errors,
        "launcher_exit_code": code,
        "configuration": configs[-1] if configs else None,
        "steady_state": steady,
        "overall": overall,
        "all_rank_exit_codes": exits,
        "setup_to_config_seconds": config_event["launcher_elapsed_seconds"]
        if config_event
        else None,
        "first_samples": {
            "interval_start_seconds": round(first["record"]["t"] - first["record"]["seconds"], 1),
            "interval_end_seconds": first["record"]["t"],
            "observed_launcher_elapsed_seconds": first["launcher_elapsed_seconds"],
            "resolution_seconds": 30,
        }
        if first
        else None,
        "scope": "One CPU rank of simulated world4; no training, Smoke3, or four-rank scalability claim.",
        "network_note": "Original rx_mb_per_s is node-wide and may include unrelated traffic.",
    }
    if (
        steady
        and isinstance(steady.get("samples_per_s"), (int, float))
        and math.isfinite(steady["samples_per_s"])
    ):
        result["comparison_to_runbook_h200_consumption"] = {
            "default_samples_per_second": 38,
            "compiled_samples_per_second": 45,
            "ratio_to_default": steady["samples_per_s"] / 38,
            "ratio_to_compiled": steady["samples_per_s"] / 45,
            "note": "References, not measured Merlin/H100 training rates or an automatic training approval.",
        }
    return result


def benchmark():
    _, setup, worker = paths()
    started = time.monotonic()
    command = [
        "timeout",
        "--signal=TERM",
        "--kill-after=30s",
        "1800s",
        "bash",
        str(setup / "merlin_loader_benchmark.sh"),
        "--original",
    ]
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    lines = queue.Queue()

    def read_lines():
        for line in proc.stdout:
            lines.put((round(time.monotonic() - started, 3), line))
        lines.put(None)

    def stop_child():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            except ProcessLookupError:
                pass

    def interrupted(signum, _frame):
        stop_child()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    threading.Thread(target=read_lines, daemon=True).start()
    records, cache_samples = [], []
    next_cache = 0
    try:
        return observe(proc, lines, records, cache_samples, next_cache, started, worker)
    finally:
        stop_child()


def observe(proc, lines, records, cache_samples, next_cache, started, worker):
    with (
        (worker / "benchmark.log").open("x") as log,
        (worker / "measurements.jsonl").open("x") as measurements,
        (worker / "cache-usage.jsonl").open("x") as caches,
    ):
        while True:
            elapsed = time.monotonic() - started
            if elapsed >= next_cache:
                sample = cache_usage(elapsed)
                cache_samples.append(sample)
                caches.write(json.dumps(sample) + "\n")
                caches.flush()
                next_cache = elapsed + 60
            try:
                event = lines.get(timeout=1)
            except queue.Empty:
                continue
            if event is None:
                break
            elapsed, line = event
            safe = sanitize(line)
            log.write(f"[+{elapsed:.3f}s] " + safe)
            log.flush()
            print(safe, end="", flush=True)
            try:
                value = json.loads(safe)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(value, dict) and any(
                key in value for key in ("num_workers_per_rank", "t", "steady_state", "overall")
            ):
                event = {"launcher_elapsed_seconds": elapsed, "record": value}
                records.append(event)
                measurements.write(json.dumps(event, allow_nan=False) + "\n")
                measurements.flush()
        code = proc.wait(timeout=40)
        sample = cache_usage(time.monotonic() - started)
        cache_samples.append(sample)
        caches.write(json.dumps(sample) + "\n")
    result = assess(records, code)
    result.update(
        launcher_wall_seconds=round(time.monotonic() - started, 3),
        cache={
            "final": cache_samples[-1],
            "max_observed_allocated_bytes": max(
                (
                    row["allocated_bytes"]
                    for row in cache_samples
                    if row["allocated_bytes"] is not None
                ),
                default=None,
            ),
            "sample_count": len(cache_samples),
            "observation_interval_seconds": 60,
            "retained_after_job": True,
        },
    )
    if cache_samples[-1]["allocated_bytes"] is None:
        result["validation_errors"].append("final_cache_usage_unavailable")
        result["status"] = "failed"
    write("benchmark-result.json", result)
    return 0 if result["status"] == "measured" else 2


def receipt(code):
    _, _, worker = paths()
    result = base()
    measured = worker / "benchmark-result.json"
    valid = measured.is_file() and json.loads(measured.read_text()).get("status") == "measured"
    if code == 0 and not valid:
        code = 3
    result.update(
        exit_code=code,
        status="measured" if code == 0 else "failed",
        ended_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        artifact_sha256={path.name: digest(path) for path in worker.iterdir() if path.is_file()},
        acceptance="Measurement completeness only. Review actual steady_state and consumption ratios before training.",
    )
    write("completion.json", result)
    print("merlin-loader-receipt: " + json.dumps(result, sort_keys=True), flush=True)
    return code


if __name__ == "__main__":
    try:
        mode = sys.argv[1]
        if mode == "job-id":
            print(job_id())
        elif mode == "gate":
            gate()
        elif mode == "start":
            start()
        elif mode == "benchmark":
            sys.exit(benchmark())
        elif mode == "receipt":
            sys.exit(receipt(int(sys.argv[2])))
        else:
            raise ValueError("unknown recorder mode")
    except Exception as error:
        print("loader-recorder-error: " + sanitize(str(error)), file=sys.stderr, flush=True)
        sys.exit(2)
