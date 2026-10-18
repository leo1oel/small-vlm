#!/usr/bin/env python3
"""Acquire the canonical ReCap publication using the unchanged approved utility.

Credentials are read only by fetch_azure_assets.container_from_env(). Never pass
them as arguments. The coordinator owns this process; it submits no cluster job.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

SOURCE_COMMIT = "61b51460eb2b46eb62b53c34e41e7900539db9f7"
STATE_SHA256 = "ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3"
NAME = "encoder-recap-clean-v1"
PREFIX = "yiming/encoder-recap-clean-v1"
SHARDS = 705
FILES = 1 + SHARDS * 3


def utc():
    return dt.datetime.now(dt.UTC).isoformat()


def atomic_json(path, value):
    part = path.with_name(path.name + ".part")
    with part.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(part, path)


def load_utility(repo):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout

    if git("rev-parse", "HEAD").decode().strip() != SOURCE_COMMIT:
        raise ValueError("source commit mismatch")
    path = repo / "devtools/fetch_azure_assets.py"
    expected = git("show", f"{SOURCE_COMMIT}:devtools/fetch_azure_assets.py")
    if path.read_bytes() != expected:
        raise ValueError("source utility modified")
    spec = importlib.util.spec_from_file_location("original_fetch_azure_assets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.WDS_DATASETS["encoder-recap"] != (NAME, PREFIX, STATE_SHA256):
        raise ValueError("publication pin mismatch")
    return module, hashlib.sha256(expected).hexdigest()


def acquire(args):
    # Azure exception strings and HTTP debug logging may contain signed URLs.
    logging.disable(logging.CRITICAL)
    root = args.dataset_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".download.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.seek(0)
    lock.truncate()
    lock.write(json.dumps({"pid": os.getpid(), "started_at": utc()}) + "\n")
    lock.flush()
    os.fsync(lock.fileno())
    started_at = utc()
    started = time.monotonic()
    receipt_path = root / "download-files.jsonl"
    completion_path = root / "download-completion.json"
    progress_path = root / "download-progress.json"
    mutex = threading.Lock()
    verified = {}
    completed_shards = set()
    prior = {}
    stop = threading.Event()
    failure = None
    source_sha = None
    counters = {"downloaded_files": 0, "reused_files": 0}

    def report(status, error_class=None):
        with mutex:
            value = {
                "status": status,
                "started_at": started_at,
                "updated_at": utc(),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "source_commit": SOURCE_COMMIT,
                "source_script_sha256": source_sha,
                "pipeline_state_sha256": STATE_SHA256,
                "dataset_root": str(root),
                "expected_files": FILES,
                "verified_files": len(verified),
                "verified_bytes": sum(item["size_bytes"] for item in verified.values()),
                "completed_shards": len(completed_shards),
                "expected_shards": SHARDS,
                "workers": args.workers,
                **counters,
            }
            if error_class:
                value["error_class"] = error_class
            atomic_json(progress_path, value)
        print(json.dumps(value, sort_keys=True), flush=True)

    try:
        utility, source_sha = load_utility(args.source_repo.resolve())
        if completion_path.exists():
            # Preserve an earlier receipt, but never expose stale success while
            # revalidating/recovering an interrupted acquisition.
            os.replace(
                completion_path, root / f"download-completion.previous-{time.time_ns()}.json"
            )
        if receipt_path.exists():
            with receipt_path.open("r+b") as handle:
                while line := handle.readline():
                    end = handle.tell()
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        # A crash may leave only the last append incomplete.
                        if handle.read(1):
                            raise ValueError("invalid interior receipt") from None
                        handle.truncate(end - len(line))
                        handle.flush()
                        os.fsync(handle.fileno())
                        break
                    if (
                        row.get("source_commit") == SOURCE_COMMIT
                        and row.get("pipeline_state_sha256") == STATE_SHA256
                    ):
                        prior[row["path"]] = row
        container = utility.container_from_env()
        sizes = {
            blob.name.removeprefix(PREFIX + "/"): int(blob.size)
            for part in ("shards/", "manifests/shards/")
            for blob in container.list_blobs(name_starts_with=f"{PREFIX}/{part}")
        }
        receipt = receipt_path.open("a")

        def fetch_file(relative, expected, small=False):
            if stop.is_set():
                raise InterruptedError("peer failed")
            destination = root / relative
            saved = prior.get(relative)
            reused = bool(
                saved
                and destination.is_file()
                and destination.stat().st_size == saved.get("size_bytes")
                and re.fullmatch(r"[0-9a-f]{64}", saved.get("sha256", ""))
                and (
                    saved["size_bytes"] == expected
                    if isinstance(expected, int)
                    else saved["sha256"] == expected
                )
            )
            # Small metadata are cheap to recheck; never reread a receipt-verified tar.
            if reused and small:
                reused = utility.sha256_file(destination) == saved["sha256"]
            if reused:
                digest = saved["sha256"]
            else:
                utility.fetch(container, f"{PREFIX}/{relative}", destination, expected)
                digest = utility.sha256_file(destination) if small else expected
                if not isinstance(digest, str):
                    raise ValueError("missing file digest")
                with destination.open("rb") as handle:
                    os.fsync(handle.fileno())
            size = destination.stat().st_size
            if relative in sizes and size != sizes[relative]:
                raise ValueError("published size mismatch")
            row = {
                "path": relative,
                "size_bytes": size,
                "sha256": digest,
                "source_commit": SOURCE_COMMIT,
                "pipeline_state_sha256": STATE_SHA256,
                "verified_at": utc(),
            }
            with mutex:
                receipt.write(json.dumps(row, sort_keys=True) + "\n")
                receipt.flush()
                os.fsync(receipt.fileno())
                verified[relative] = {key: row[key] for key in ("path", "size_bytes", "sha256")}
                counters["reused_files" if reused else "downloaded_files"] += 1

        fetch_file("manifests/pipeline-state.json", STATE_SHA256, small=True)
        state = json.loads((root / "manifests/pipeline-state.json").read_text())
        if state["next_shard_index"] != SHARDS:
            raise ValueError("publication shape mismatch")

        def shard(index):
            tar = f"{NAME}-{index:06d}.tar"
            manifest = f"manifests/shards/{tar}.manifest.json"
            fetch_file(manifest, sizes[manifest], small=True)
            digest = json.loads((root / manifest).read_text())["archive_sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid archive digest")
            fetch_file(f"shards/{tar}", digest)
            fetch_file(f"shards/{tar}.idx", sizes[f"shards/{tar}.idx"], small=True)
            with mutex:
                completed_shards.add(index)

        report("downloading")
        with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(shard, index) for index in range(SHARDS)}
            while pending:
                done, pending = futures.wait(
                    pending, timeout=30, return_when=futures.FIRST_EXCEPTION
                )
                for future in done:
                    if future.cancelled():
                        continue
                    error = future.exception()
                    if error is not None and failure is None:
                        failure = type(error).__name__
                        stop.set()
                        for queued in pending:
                            queued.cancel()
                report("stopping" if failure else "downloading", failure)
        if failure:
            raise RuntimeError(failure)
        if len(verified) != FILES or len(completed_shards) != SHARDS:
            raise ValueError("incomplete publication")
        receipt.close()
        completion = {
            "status": "verified",
            "source_commit": SOURCE_COMMIT,
            "source_script_sha256": source_sha,
            "pipeline_state_sha256": STATE_SHA256,
            "dataset_root": str(root),
            "source_prefix": PREFIX,
            "started_at": started_at,
            "completed_at": utc(),
            "shard_count": SHARDS,
            "total_files": FILES,
            "total_bytes": sum(row["size_bytes"] for row in verified.values()),
            "files": [verified[path] for path in sorted(verified)],
            "verification": "original fetch SHA256 for tars/state; blob size plus SHA256 receipt for metadata",
            "resume_policy": "exclusive lock; fsynced receipt plus size; metadata rehashed; worker copy hashes all files",
        }
        atomic_json(completion_path, completion)
        report("verified")
        return 0
    except BaseException as error:
        stop.set()
        error_class = failure or type(error).__name__
        report("failed", error_class)
        return 130 if isinstance(error, KeyboardInterrupt) else 1
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64, choices=range(1, 65))
    args = parser.parse_args()
    try:
        return acquire(args)
    except BaseException as error:
        # Never print exception text or a traceback containing a signed request URL.
        print(json.dumps({"status": "failed", "error_class": type(error).__name__}), flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    sys.exit(main())
