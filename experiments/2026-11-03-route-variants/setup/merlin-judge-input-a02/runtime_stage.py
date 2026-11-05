import csv

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import hashlib

import importlib.metadata

import json

import os

from pathlib import Path

import re

import shutil

import socket

import stat

import subprocess

import sys

import tarfile

import threading

import time

def command(args, timeout=20):
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return {"exit_code": result.returncode, "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip()}

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def create_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

def runtime_manifest():
    return json.loads((Path(os.environ["VLM_RUNTIME_ROOT"]) / "setup/runtime-manifest.json").read_text())

def validate_runtime():
    manifest = runtime_manifest()
    if manifest.get("approved_commit") != "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1":
        raise RuntimeError("runtime bundle approved_commit mismatch")
    if manifest.get("uv_lock_sha256") != sha256(Path(os.environ["REPO"]) / "uv.lock"):
        raise RuntimeError("runtime bundle uv.lock mismatch")
    paths = manifest["paths"]
    if paths["venv"] != os.environ["VLM_VENV"]:
        raise RuntimeError("runtime bundle venv path mismatch")
    root = Path(os.environ["VLM_RUNTIME_ROOT"]).resolve()
    for key in ("venv", "python_root", "cuda_home", "cuda_compat_dir"):
        if not Path(paths[key]).resolve().is_relative_to(root):
            raise RuntimeError(f"runtime {key} escapes the fixed local runtime root")
    for key, relative in (("venv", "bin/python"), ("cuda_home", "bin/nvcc"),
                          ("cuda_compat_dir", "libcuda.so.1")):
        if not (Path(paths[key]) / relative).exists():
            raise RuntimeError(f"runtime missing {key}/{relative}")
    for key, env in (("cuda_home", "VLM_CUDA_HOME"), ("cuda_compat_dir", "VLM_CUDA_COMPAT_DIR")):
        if os.environ.get(env) and os.environ[env] != paths[key]:
            raise RuntimeError(f"{env} disagrees with the verified runtime bundle")
    return manifest

def copy_runtime_archive(source, cached, expected, workers=16,
                         range_bytes=128 * 1024 * 1024, buffer_bytes=4 * 1024 * 1024):
    """Copy bounded independent NAS ranges, then verify the complete local file."""
    if not 1 <= workers <= 16 or not 1 <= range_bytes <= 128 * 1024 * 1024 or not 1 <= buffer_bytes <= 4 * 1024 * 1024:
        raise ValueError("runtime copy exceeds its worker/range/buffer bounds")
    source, cached = Path(source), Path(cached)
    original = source.stat()
    if not stat.S_ISREG(original.st_mode) or original.st_size <= 0:
        raise RuntimeError("runtime source must be a nonempty regular file")
    if original.st_size > shutil.disk_usage(cached.parent).free:
        raise RuntimeError("insufficient worker-local space to copy runtime archive")

    def identity(value):
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)

    def check_source(value):
        if identity(value) != identity(original):
            raise RuntimeError("runtime source changed during staging")

    started = time.monotonic()
    copied = 0
    lock = threading.Lock()
    stop = threading.Event()
    count = (original.st_size + range_bytes - 1) // range_bytes
    actual_workers = min(workers, count)

    def progress(phase, **extra):
        with lock:
            transferred = copied
        elapsed = time.monotonic() - started
        value = {"phase": phase, "source": str(source), "destination": str(cached),
                 "source_bytes": original.st_size, "copied_bytes": transferred,
                 "elapsed_seconds": round(elapsed, 3),
                 "workers": actual_workers, **extra}
        print("runtime-stage-progress: " + json.dumps(value, sort_keys=True), flush=True)

    # Exclusive creation keeps interrupted or unverified copies fail-closed.
    destination = os.open(cached, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.ftruncate(destination, original.st_size)

        def copy_range(begin):
            nonlocal copied
            end = min(begin + range_bytes, original.st_size)
            # Each range has an independent NAS descriptor and file position.
            with source.open("rb", buffering=0) as incoming:
                check_source(os.fstat(incoming.fileno()))
                offset = begin
                while offset < end:
                    if stop.is_set():
                        return
                    block = os.pread(incoming.fileno(), min(buffer_bytes, end - offset), offset)
                    if not block:
                        raise RuntimeError("short read while staging runtime archive")
                    view = memoryview(block)
                    written = 0
                    while written < len(view):
                        size = os.pwrite(destination, view[written:], offset + written)
                        if size <= 0:
                            raise RuntimeError("short write while staging runtime archive")
                        written += size
                    offset += written
                    with lock:
                        copied += written
                    del view, block
                check_source(os.fstat(incoming.fileno()))

        progress("copy-start", range_bytes=range_bytes, buffer_bytes=buffer_bytes)
        with ThreadPoolExecutor(max_workers=actual_workers) as pool:
            pending = {pool.submit(copy_range, begin)
                       for begin in range(0, original.st_size, range_bytes)}
            next_progress = started + 30
            try:
                while pending:
                    finished, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
                    if time.monotonic() >= next_progress:
                        progress("copy")
                        next_progress = time.monotonic() + 30
            except BaseException:
                stop.set()
                for future in pending:
                    future.cancel()
                raise
        if copied != original.st_size:
            raise RuntimeError("runtime copy byte count mismatch")
        os.fsync(destination)
        check_source(source.stat())
    finally:
        os.close(destination)
    copy_seconds = time.monotonic() - started
    progress("copy-complete")

    # Hash only the local copy; no second read of the large NAS archive.
    hash_started = time.monotonic()
    progress("sha256-local-start")
    digest = hashlib.sha256()
    hashed = 0
    with cached.open("rb") as incoming:
        local_original = os.fstat(incoming.fileno())
        for block in iter(lambda: incoming.read(buffer_bytes), b""):
            digest.update(block)
            hashed += len(block)
        if identity(os.fstat(incoming.fileno())) != identity(local_original):
            raise RuntimeError("local runtime archive changed during SHA256 verification")
    if identity(cached.stat()) != identity(local_original):
        raise RuntimeError("local runtime archive was replaced during SHA256 verification")
    check_source(source.stat())
    if hashed != original.st_size or digest.hexdigest() != expected:
        raise RuntimeError("runtime archive SHA256 mismatch")
    hash_seconds = time.monotonic() - hash_started
    progress("sha256-local-verified", hashed_bytes=hashed, sha256_seconds=round(hash_seconds, 3))
    return {"method": "parallel_nas_ranges_then_local_sha256", "source_bytes": original.st_size,
            "copied_bytes": copied, "hashed_local_bytes": hashed, "workers": actual_workers,
            "ranges": count, "range_bytes": range_bytes, "buffer_bytes": buffer_bytes,
            "copy_seconds": round(copy_seconds, 3),
            "copy_mb_per_second": round(copied / max(copy_seconds, 1e-9) / 1e6, 3),
            "sha256_seconds": round(hash_seconds, 3), "source_unchanged": True}

def stage():
    started = time.monotonic()
    source = os.environ.get("VLM_RUNTIME_ARCHIVE", "")
    expected = os.environ.get("VLM_RUNTIME_SHA256", "")
    if not source or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError("missing_runtime_bundle: set VLM_RUNTIME_ARCHIVE and its verified VLM_RUNTIME_SHA256")
    root = Path(os.environ["VLM_RUNTIME_ROOT"])
    if str(root) != "/tmp/small-vlm-seed-runtime":
        raise RuntimeError("this archive preserves absolute interpreter links; use /tmp/small-vlm-seed-runtime")
    ready = root / ".verified-bundle.sha256"
    reused = root.exists()
    staging = {"method": "reuse_verified_runtime"}
    if reused:
        if not ready.is_file() or ready.read_text().strip() != expected:
            raise RuntimeError("runtime path already exists without this verified bundle; refusing to overwrite")
    else:
        root.mkdir(mode=0o700)
        cached = root / ".runtime.tar"
        staging = copy_runtime_archive(source, cached, expected)
        print("runtime-stage-progress: " + json.dumps({"phase": "validate-local-tar"}), flush=True)
        with tarfile.open(cached) as archive:
            members = archive.getmembers()
            for member in members:
                target = root / member.name
                if Path(member.name).is_absolute() or not target.resolve().is_relative_to(root):
                    raise RuntimeError("runtime archive member escapes the fixed root")
                if member.isdev() or member.isfifo():
                    raise RuntimeError("runtime archive contains an unsupported special file")
                if member.issym() or member.islnk():
                    link = Path(member.linkname)
                    resolved = link if link.is_absolute() else (target.parent if member.issym() else root) / link
                    if not resolved.resolve().is_relative_to(root):
                        raise RuntimeError("runtime archive link escapes the fixed root")
            if sum(member.size for member in members) > shutil.disk_usage(root).free:
                raise RuntimeError("insufficient worker-local space to extract runtime bundle")
        extract_started = time.monotonic()
        print("runtime-stage-progress: " + json.dumps({"phase": "extract-local-tar"}), flush=True)
        subprocess.run(["tar", "--extract", "--file", str(cached), "--directory", str(root),
                        "--no-same-owner"], check=True, timeout=240)
        staging["extract_seconds"] = round(time.monotonic() - extract_started, 3)
        validate_runtime()
        with ready.open("x") as handle:
            handle.write(expected + "\n")
        cached.unlink()
    manifest = validate_runtime()
    staging["total_seconds"] = round(time.monotonic() - started, 3)
    result = {"archive": source, "sha256": expected, "reused": reused, "manifest": manifest,
              "staging": staging}
    create_json(Path(os.environ["VLM_SMOKE_DIR"]) / "runtime.json", result)
    print("runtime-stage: " + json.dumps(result, sort_keys=True), flush=True)

if __name__ == "__main__":
    stage()
