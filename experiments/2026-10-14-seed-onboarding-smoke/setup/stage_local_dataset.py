#!/usr/bin/env python3
"""Stage the complete pinned ReCap corpus from verified NAS files to local disk."""

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

STATE_SHA = "ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3"
DATASET = "encoder-recap-clean-v1"
RESERVE = 32 << 30


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def stamp(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev]


def contract():
    source = Path(os.environ["VLM_NAS_RECAP"])
    receipt = Path(os.environ["VLM_DATA_RECEIPT"])
    target = Path(os.environ["VLM_RECAP_WDS"])
    if target != Path("/tmp/small-vlm-seed-data") / DATASET or source == target:
        raise RuntimeError("unexpected node-local dataset destination")
    raw = receipt.read_bytes()
    info = json.loads(raw)
    if info.get("status") != "verified" or info.get("pipeline_state_sha256") != STATE_SHA:
        raise RuntimeError("NAS dataset has no verified pinned completion receipt")
    rows = info.get("files", [])
    byname = {}
    expected = {"manifests/pipeline-state.json"}
    for index in range(705):
        tar = f"{DATASET}-{index:06d}.tar"
        expected.update(
            (f"manifests/shards/{tar}.manifest.json", f"shards/{tar}", f"shards/{tar}.idx")
        )
    for row in rows:
        name = row["path"]
        if (
            name in byname
            or name not in expected
            or type(row.get("size_bytes")) is not int
            or row["size_bytes"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", row.get("sha256", ""))
        ):
            raise RuntimeError("invalid or duplicate NAS dataset file record")
        byname[name] = row
    if set(byname) != expected or byname["manifests/pipeline-state.json"]["sha256"] != STATE_SHA:
        raise RuntimeError("NAS receipt must contain the original complete 2116-file corpus")
    return source, receipt, target, byname, hashlib.sha256(raw).hexdigest()


def metadata(target, rows):
    state_path = target / "manifests/pipeline-state.json"
    if sha(state_path) != STATE_SHA:
        raise RuntimeError("local pipeline-state hash mismatch")
    state = json.loads(state_path.read_text())
    if state["next_shard_index"] != 705 or state["published_sample_count"] != 7046382:
        raise RuntimeError("local dataset count differs from the approved corpus")
    for index in range(705):
        tar = f"{DATASET}-{index:06d}.tar"
        name = f"manifests/shards/{tar}.manifest.json"
        if sha(target / name) != rows[name]["sha256"]:
            raise RuntimeError("local shard manifest hash mismatch")
        manifest = json.loads((target / name).read_text())
        if manifest["archive_sha256"] != rows[f"shards/{tar}"]["sha256"]:
            raise RuntimeError("tar receipt differs from original archive_sha256")


def verify(source, receipt, target, rows, receipt_sha):
    ready = json.loads((target / ".local-complete.json").read_text())
    index = target / ".local-files.json"
    if (
        ready.get("status") != "verified"
        or ready.get("download_completion_sha256") != receipt_sha
        or ready.get("files_sha256") != sha(index)
        or ready.get("host") != socket.gethostname()
    ):
        raise RuntimeError("local dataset marker does not match this host/download receipt")
    saved = json.loads(index.read_text())
    if len(saved) != len(rows):
        raise RuntimeError("local dataset file count changed")
    for row in saved:
        name = row["path"]
        if (
            name not in rows
            or row["sha256"] != rows[name]["sha256"]
            or row["size_bytes"] != rows[name]["size_bytes"]
            or row["stat"] != stamp(target / name)
        ):
            raise RuntimeError("verified local dataset file changed: " + name)
    metadata(target, rows)
    return ready, saved


def main():
    mode = sys.argv[1]
    source, receipt, target, rows, receipt_sha = contract()
    if mode == "verify":
        verify(source, receipt, target, rows, receipt_sha)
        return
    if mode != "stage":
        raise RuntimeError("usage: stage_local_dataset.py stage|verify")
    worker = Path(os.environ.get("VLM_WORKER_DIR", os.environ.get("VLM_SMOKE_DIR", "")))
    if not worker.is_dir():
        raise RuntimeError("worker receipt directory must exist")
    started = time.monotonic()
    reused = (target / ".local-complete.json").is_file()
    if reused:
        ready, saved = verify(source, receipt, target, rows, receipt_sha)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        mount = subprocess.check_output(
            [
                "findmnt",
                "--json",
                "--target",
                str(target.parent),
                "--output",
                "TARGET,SOURCE,FSTYPE",
            ],
            text=True,
        )
        filesystem = json.loads(mount)["filesystems"][0]
        if (
            filesystem["fstype"].lower()
            in ("tmpfs", "ramfs", "nfs", "nfs4", "cifs", "smb3", "fuse", "fuse.blobfuse")
            or ":" in filesystem["source"]
        ):
            raise RuntimeError(
                "dataset destination must be node-local disk, not network storage or RAM"
            )
        total = sum(row["size_bytes"] for row in rows.values())
        free = shutil.disk_usage(target.parent).free
        if free < total + RESERVE:
            raise RuntimeError(
                f"insufficient local disk: free={free}, dataset={total}, reserve={RESERVE}"
            )
        target.mkdir()  # A partial prior copy must be investigated, never silently reused.
        print(
            f"dataset-stage: source={source} destination={target} files={len(rows)} bytes={total} free={free}",
            flush=True,
        )

        def copy(row):
            name = row["path"]
            src, dst = source / name, target / name
            if src.is_symlink() or not src.is_file():
                raise RuntimeError("NAS source is not an immutable regular file: " + name)
            before = stamp(src)
            if before[0] != row["size_bytes"]:
                raise RuntimeError("NAS source size mismatch: " + name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            copied = 0
            with src.open("rb") as inp, dst.open("xb") as out:
                for block in iter(lambda: inp.read(4 << 20), b""):
                    out.write(block)
                    h.update(block)
                    copied += len(block)
                out.flush()
                os.fsync(out.fileno())
            if (
                stamp(src) != before
                or copied != row["size_bytes"]
                or h.hexdigest() != row["sha256"]
            ):
                raise RuntimeError("NAS copy changed or failed SHA256: " + name)
            return {**row, "stat": stamp(dst)}

        saved, copied, last = [], 0, time.monotonic()
        # Parallel files preserve original names; original loader controls shard/sample order.
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            jobs = [pool.submit(copy, row) for row in rows.values()]
            for future in concurrent.futures.as_completed(jobs):
                item = future.result()
                saved.append(item)
                copied += item["size_bytes"]
                if time.monotonic() - last >= 30:
                    elapsed = time.monotonic() - started
                    print(
                        f"dataset-stage: files={len(saved)}/{len(rows)} bytes={copied}/{total} elapsed_s={elapsed:.1f} MiB_s={copied / elapsed / (1 << 20):.1f}",
                        flush=True,
                    )
                    last = time.monotonic()
        if sha(receipt) != receipt_sha:
            raise RuntimeError("NAS download completion changed during local copy")
        metadata(target, rows)
        saved.sort(key=lambda row: row["path"])
        write(target / ".local-files.json", saved)
        ready = {
            "schema": "small-vlm-local-dataset/v1",
            "status": "verified",
            "host": socket.gethostname(),
            "source": str(source),
            "destination": str(target),
            "download_completion_sha256": receipt_sha,
            "file_count": len(saved),
            "total_bytes": total,
            "pipeline_state_sha256": STATE_SHA,
            "shards": 705,
            "samples": 7046382,
            "parallel_files": 16,
            "buffer_bytes": 4 << 20,
            "filesystem": filesystem,
            "free_bytes_before": free,
            "reserve_bytes": RESERVE,
            "copy_seconds": time.monotonic() - started,
            "files_sha256": sha(target / ".local-files.json"),
        }
        write(target / ".local-complete.json", ready)
    write(worker / "data-files.json", saved)
    result = {
        **ready,
        "reused_verified_local_copy": reused,
        "download_completion_path": str(receipt),
        "data_files_sha256": sha(worker / "data-files.json"),
        "stage_seconds": time.monotonic() - started,
        "job_id": os.environ.get("VLM_JOB_ID"),
        "free_bytes_after": shutil.disk_usage(target).free,
    }
    write(worker / "data-stage.json", result)
    print(
        f"dataset-stage: verified files={len(saved)} bytes={ready['total_bytes']} reused={reused} seconds={result['stage_seconds']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
