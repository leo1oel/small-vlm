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
SUFFIX = sys.argv[1] if len(sys.argv) == 2 else "a01"
assert len(sys.argv) <= 2 and SUFFIX in ("a01", "a02"), "expected optional a01 or a02"
ATTEMPT = ROOT / ("setup/hdfs-mirror-" + SUFFIX)
DEST = "hdfs://harunava/home/byte_malia_gcp_aiic/liushuai/small-vlm/datasets/encoder-recap-clean-v1"
STAGING = DEST + ".upload-" + SUFFIX
RECEIPT_SHA = "309c5c3ec3313b03d1f2213f8b0d59d6d575cd63ef27d0bbdb4c1ae2224ca694"
STATE_SHA = "ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3"
HDFS = "/opt/tiger/arnold/hdfs_client/hdfs"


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
    command = [HDFS, "dfs", *args]
    log = ATTEMPT / (label + ".log")
    started = time.monotonic()
    timed_out = False
    with log.open("x") as f:
        child = subprocess.Popen(
            command, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(child.pid, signal.SIGKILL)
            code = child.wait(timeout=30)
    value = {
        "command": command,
        "exit_code": code,
        "timed_out": timed_out,
        "elapsed_seconds": time.monotonic() - started,
        "log": str(log),
    }
    write(ATTEMPT / (label + ".json"), value)
    if code or timed_out:
        raise RuntimeError(f"{label} failed: exit={code}, timed_out={timed_out}; see {log}")
    return value


def absent(uri):
    result = subprocess.run([HDFS, "dfs", "-test", "-e", uri], capture_output=True, timeout=60)
    if result.returncode != 1 or result.stdout:
        raise RuntimeError("destination exists or HDFS existence check failed: " + uri)


def readback(row):
    uri = STAGING + "/" + row["path"]
    # Streaming reads exercise HDFS checksums as well as the canonical SHA256.
    log = ATTEMPT / ("readback-" + row["path"].replace("/", "_") + ".log")
    digest, size = hashlib.sha256(), 0
    with log.open("x") as err:
        child = subprocess.Popen([HDFS, "dfs", "-cat", uri], stdout=subprocess.PIPE, stderr=err)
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
    if code or size != row["size_bytes"] or digest.hexdigest() != row["sha256"]:
        raise RuntimeError("HDFS readback failed: " + row["path"])
    return {**row, "readback_sha256": digest.hexdigest()}


def main():
    os.umask(0o077)
    started = time.monotonic()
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
        },
    )
    phase = "validate_source"
    try:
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
        phase = "create_directory"
        write(
            ATTEMPT / "progress.json",
            {"status": "running", "phase": phase, "updated_at": utc()},
            True,
        )
        run(["-mkdir", "-p", STAGING], "mkdir", 180)
        for directory in ("manifests", "shards"):
            phase = "upload_" + directory
            write(
                ATTEMPT / "progress.json",
                {"status": "running", "phase": phase, "updated_at": utc()},
                True,
            )
            run(["-put", "-t", "16", str(SOURCE / directory), STAGING], phase)
        phase = "sha256_readback"
        verified, total, last = [], 0, time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            tasks = [pool.submit(readback, row) for row in rows]
            for future in concurrent.futures.as_completed(tasks):
                row = future.result()
                verified.append(row)
                total += row["size_bytes"]
                if time.monotonic() - last >= 30 or len(verified) == len(rows):
                    value = {
                        "status": "running",
                        "phase": phase,
                        "updated_at": utc(),
                        "verified_files": len(verified),
                        "verified_bytes": total,
                        "total_files": len(rows),
                        "total_bytes": 575135408302,
                    }
                    write(ATTEMPT / "progress.json", value, True)
                    print(json.dumps(value), flush=True)
                    last = time.monotonic()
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
        value = {
            **ready,
            "finished_at": utc(),
            "exit_code": 0,
            "elapsed_seconds": time.monotonic() - started,
        }
        write(ATTEMPT / "completion.json", value)
        print(json.dumps(value), flush=True)
    except Exception as exc:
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
