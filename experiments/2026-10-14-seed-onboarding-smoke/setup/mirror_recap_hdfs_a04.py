#!/usr/bin/env python3
"""Mirror the original verified corpus to HDFS without allocating any GPU."""

import concurrent.futures
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed")
SOURCE = ROOT / "datasets/encoder-recap-clean-v1"
SUFFIX = "a04"
assert len(sys.argv) == 1, "a04 has no command-line options"
RECOVERY = ROOT / "setup/hdfs-recovery-check-20261016T033938Z/completion.json"
RECOVERY_SHA = "69f8b87a2a9665dfdb89229b6c49f862ac2a9f6084829255610b81f36302f4c7"
ATTEMPT = ROOT / ("setup/hdfs-mirror-" + SUFFIX)
DEST = "hdfs://harunava/home/byte_malia_gcp_aiic/liushuai/small-vlm/datasets/encoder-recap-clean-v1"
STAGING = DEST + ".upload-" + SUFFIX
RECEIPT_SHA = "309c5c3ec3313b03d1f2213f8b0d59d6d575cd63ef27d0bbdb4c1ae2224ca694"
STATE_SHA = "ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3"
HDFS = "/opt/tiger/arnold/hdfs_client/hdfs"
OLD_STAGING = DEST + ".upload-a02"
STOP = threading.Event()
ACTIVE = set()
ACTIVE_LOCK = threading.Lock()


def utc():
    return datetime.now(UTC).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value, replace=False):
    target = path.with_suffix(path.suffix + ".tmp") if replace else path
    with target.open("w" if replace else "x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    if replace:
        os.replace(target, path)


def run(args, label, timeout=7200):
    if STOP.is_set():
        raise RuntimeError("a04 stopped after a failed operation")
    command = [HDFS, "dfs", *args]
    log = ATTEMPT / (label + ".log")
    started = time.monotonic()
    timed_out = False
    with log.open("x") as f:
        child = subprocess.Popen(
            command, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        with ACTIVE_LOCK:
            ACTIVE.add(child.pid)
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(child.pid, signal.SIGKILL)
            code = child.wait(timeout=30)
        finally:
            with ACTIVE_LOCK:
                ACTIVE.discard(child.pid)
    value = {
        "command": command,
        "exit_code": code,
        "timed_out": timed_out,
        "elapsed_seconds": time.monotonic() - started,
        "log": str(log),
    }
    write(ATTEMPT / (label + ".json"), value)
    if code or timed_out:
        stop_children()
        raise RuntimeError(f"{label} failed: exit={code}, timed_out={timed_out}; see {log}")
    return value


def stop_children():
    STOP.set()
    with ACTIVE_LOCK:
        for pid in list(ACTIVE):
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def absent(uri):
    command = [HDFS, "dfs", "-test", "-e", uri]
    result = subprocess.run(command, capture_output=True, timeout=45)
    # This native wrapper prints exactly "exit status 1" for an absent path.
    # Any other stderr, including RPC/failover diagnostics, remains fatal.
    clean_absence = (
        result.returncode == 1
        and not result.stdout
        and result.stderr.strip() in (b"", b"exit status 1")
    )
    label = "absence-" + str(time.time_ns())
    write(
        ATTEMPT / (label + ".json"),
        {
            "command": command,
            "exit_code": result.returncode,
            "stdout": result.stdout.decode(errors="replace"),
            "stderr": result.stderr.decode(errors="replace"),
            "clean_absence": clean_absence,
        },
    )
    if not clean_absence:
        raise RuntimeError("destination exists or HDFS existence check is not clean: " + uri)


def copy_existing(row):
    run(
        ["-cp", OLD_STAGING + "/" + row["path"], STAGING + "/" + row["path"]],
        "reuse-" + row["path"].replace("/", "_"),
        1800,
    )
    return row


def parallel_rows(rows, function, phase):
    completed, total, last = [], 0, time.monotonic()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=16)
    tasks = []
    try:
        tasks = [pool.submit(function, row) for row in rows]
        for future in concurrent.futures.as_completed(tasks):
            row = future.result()
            completed.append(row)
            total += row["size_bytes"]
            if time.monotonic() - last >= 30 or len(completed) == len(rows):
                value = {
                    "status": "running",
                    "phase": phase,
                    "updated_at": utc(),
                    "completed_files": len(completed),
                    "completed_bytes": total,
                    "phase_files": len(rows),
                    "phase_bytes": sum(r["size_bytes"] for r in rows),
                }
                write(ATTEMPT / "progress.json", value, True)
                print(json.dumps(value), flush=True)
                last = time.monotonic()
    except BaseException:
        stop_children()
        for future in tasks:
            future.cancel()
        raise
    finally:
        pool.shutdown(wait=True)
    return completed


def readback(row):
    if STOP.is_set():
        raise RuntimeError("a04 readback stopped")
    uri = STAGING + "/" + row["path"]
    # Streaming reads exercise HDFS checksums as well as the canonical SHA256.
    log = ATTEMPT / ("readback-" + row["path"].replace("/", "_") + ".log")
    digest, size = hashlib.sha256(), 0
    with log.open("x") as err:
        child = subprocess.Popen(
            [HDFS, "dfs", "-cat", uri], stdout=subprocess.PIPE, stderr=err, start_new_session=True
        )
        with ACTIVE_LOCK:
            ACTIVE.add(child.pid)
        timer = threading.Timer(1800, child.kill)
        timer.daemon = True
        timer.start()
        try:
            for block in iter(lambda: child.stdout.read(4 << 20), b""):
                digest.update(block)
                size += len(block)
            code = child.wait(timeout=60)
        finally:
            timer.cancel()
            child.stdout.close()
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=30)
            with ACTIVE_LOCK:
                ACTIVE.discard(child.pid)
    if code or size != row["size_bytes"] or digest.hexdigest() != row["sha256"]:
        stop_children()
        raise RuntimeError("HDFS readback failed: " + row["path"])
    return {**row, "readback_sha256": digest.hexdigest()}


def main():
    os.umask(0o077)
    started = time.monotonic()
    ATTEMPT.mkdir(exist_ok=False)
    write(
        ATTEMPT / "start.json",
        {
            "started_at": utc(),
            "pid": os.getpid(),
            "source": str(SOURCE),
            "destination": DEST,
            "staging": STAGING,
            "script_sha256": sha(__file__),
            "gpus": 0,
            "automatic_retries": 0,
            "recovery_receipt": str(RECOVERY),
            "recovery_sha256": RECOVERY_SHA,
            "reuse_candidates_from": OLD_STAGING,
            "previous_attempt_unchanged": True,
        },
    )
    phase = "validate_source"
    try:
        assert sha(RECOVERY) == RECOVERY_SHA, "recovery receipt changed"
        assert json.loads(RECOVERY.read_text())["status"] == "read_write_verified"
        receipt = SOURCE / "download-completion.json"
        assert sha(receipt) == RECEIPT_SHA, "original completion receipt changed"
        info = json.loads(receipt.read_text())
        assert info["status"] == "verified" and info["pipeline_state_sha256"] == STATE_SHA
        rows = info["files"]
        expected = {"manifests/pipeline-state.json"}
        for i in range(705):
            tar = f"encoder-recap-clean-v1-{i:06d}.tar"
            expected.update(
                (f"manifests/shards/{tar}.manifest.json", f"shards/{tar}", f"shards/{tar}.idx")
            )
        assert len(rows) == len(expected) == 2116
        assert {r["path"] for r in rows} == expected
        assert sum(r["size_bytes"] for r in rows) == 575135408302
        for row in rows:
            p = SOURCE / row["path"]
            assert not p.is_symlink() and p.is_file() and p.stat().st_size == row["size_bytes"]
            assert re.fullmatch("[0-9a-f]{64}", row["sha256"])
        assert sha(SOURCE / "manifests/pipeline-state.json") == STATE_SHA
        actual = {
            str(p.relative_to(SOURCE))
            for directory in ("manifests", "shards")
            for p in (SOURCE / directory).rglob("*")
            if p.is_file()
        }
        assert actual == expected, "unexpected source payload files"
        absent(DEST)
        absent(STAGING)
        phase = "inspect_old_staging"
        listing = subprocess.run(
            [HDFS, "dfs", "-ls", "-R", OLD_STAGING], capture_output=True, timeout=45
        )
        (ATTEMPT / "old-staging.stdout").write_bytes(listing.stdout)
        (ATTEMPT / "old-staging.stderr").write_bytes(listing.stderr)
        assert listing.returncode == 0, "could not inspect retained a02 staging"
        candidates = set()
        row_map = {row["path"]: row for row in rows}
        for line in listing.stdout.decode().splitlines():
            parts = line.split()
            if len(parts) < 8 or not parts[0].startswith("-"):
                continue
            assert parts[-1].startswith(OLD_STAGING + "/"), "unexpected listing path"
            relative = parts[-1][len(OLD_STAGING) + 1 :]
            if relative in row_map and int(parts[4]) == row_map[relative]["size_bytes"]:
                candidates.add(relative)
        reuse = [row for row in rows if row["path"] in candidates]
        pending = [row for row in rows if row["path"] not in candidates]
        write(
            ATTEMPT / "transfer-plan.json",
            {
                "candidate_files": len(reuse),
                "candidate_bytes": sum(r["size_bytes"] for r in reuse),
                "upload_files": len(pending),
                "upload_bytes": sum(r["size_bytes"] for r in pending),
                "candidate_validation": "not trusted until full destination SHA256 readback",
                "old_staging_retained": OLD_STAGING,
                "rows": rows,
                "reuse_paths": sorted(candidates),
            },
        )
        phase = "create_directory"
        write(
            ATTEMPT / "progress.json",
            {"status": "running", "phase": phase, "updated_at": utc()},
            True,
        )
        run(["-mkdir", "-p", STAGING + "/manifests/shards", STAGING + "/shards"], "mkdir", 180)
        phase = "reuse_a02_candidates"
        parallel_rows(reuse, copy_existing, phase)
        for directory in ("manifests", "manifests/shards", "shards"):
            selected = [row for row in pending if str(Path(row["path"]).parent) == directory]
            if not selected:
                continue
            phase = "upload_" + directory.replace("/", "_")
            write(
                ATTEMPT / "progress.json",
                {
                    "status": "running",
                    "phase": phase,
                    "updated_at": utc(),
                    "upload_files": len(selected),
                    "upload_bytes": sum(r["size_bytes"] for r in selected),
                },
                True,
            )
            run(
                [
                    "-put",
                    "-t",
                    "16",
                    *[str(SOURCE / row["path"]) for row in selected],
                    STAGING + "/" + directory,
                ],
                phase,
            )
        phase = "sha256_readback"
        verified = parallel_rows(rows, readback, phase)
        total = sum(row["size_bytes"] for row in verified)
        assert len(verified) == 2116 and total == 575135408302
        inventory = subprocess.run(
            [HDFS, "dfs", "-ls", "-R", STAGING], capture_output=True, timeout=45
        )
        assert inventory.returncode == 0
        (ATTEMPT / "verified-tree.stdout").write_bytes(inventory.stdout)
        actual = {}
        for line in inventory.stdout.decode().splitlines():
            parts = line.split()
            if len(parts) >= 8 and parts[0].startswith("-"):
                assert parts[-1].startswith(STAGING + "/")
                actual[parts[-1][len(STAGING) + 1 :]] = int(parts[4])
        assert actual == {row["path"]: row["size_bytes"] for row in rows}, "HDFS inventory mismatch"
        assert sha(receipt) == RECEIPT_SHA, "source receipt changed during transfer"
        verified.sort(key=lambda r: r["path"])
        write(ATTEMPT / "files.json", verified)
        ready = {
            "schema": "small-vlm-hdfs-mirror/v1",
            "status": "verified",
            "source": str(SOURCE),
            "destination": DEST,
            "verified_at": utc(),
            "download_completion_sha256": RECEIPT_SHA,
            "pipeline_state_sha256": STATE_SHA,
            "files_sha256": sha(ATTEMPT / "files.json"),
            "file_count": len(verified),
            "total_bytes": total,
            "parallel_files": 16,
            "verification": "all canonical files read back through HDFS and SHA256 matched",
            "recovery_receipt_sha256": RECOVERY_SHA,
            "reused_candidate_files": len(reuse),
            "reused_candidate_bytes": sum(r["size_bytes"] for r in reuse),
            "nas_uploaded_files": len(pending),
            "old_staging_retained": OLD_STAGING,
        }
        write(ATTEMPT / "hdfs-complete.json", ready)
        run(
            ["-put", str(ATTEMPT / "hdfs-complete.json"), STAGING + "/.hdfs-complete.json"],
            "publish_marker",
            180,
        )
        run(["-put", str(receipt), STAGING + "/download-completion.json"], "publish_receipt", 180)
        phase = "publish"
        absent(DEST)
        run(["-mv", STAGING, DEST], "publish_directory", 180)
        final_marker = subprocess.run(
            [HDFS, "dfs", "-cat", DEST + "/.hdfs-complete.json"], capture_output=True, timeout=45
        )
        final_receipt = subprocess.run(
            [HDFS, "dfs", "-cat", DEST + "/download-completion.json"],
            capture_output=True,
            timeout=45,
        )
        assert final_marker.returncode == final_receipt.returncode == 0
        assert final_marker.stdout == (ATTEMPT / "hdfs-complete.json").read_bytes()
        assert hashlib.sha256(final_receipt.stdout).hexdigest() == RECEIPT_SHA
        value = {
            **ready,
            "finished_at": utc(),
            "exit_code": 0,
            "elapsed_seconds": time.monotonic() - started,
        }
        write(ATTEMPT / "completion.json", value)
        print(json.dumps(value), flush=True)
    except Exception as exc:
        stop_children()
        write(
            ATTEMPT / "completion.json",
            {
                "status": "failed",
                "phase": phase,
                "finished_at": utc(),
                "exit_code": 1,
                "error": str(exc),
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        raise


if __name__ == "__main__":
    main()
