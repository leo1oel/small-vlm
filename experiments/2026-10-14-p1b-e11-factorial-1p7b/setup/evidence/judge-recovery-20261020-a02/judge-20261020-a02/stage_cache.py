"""Worker-local inference inputs. Caller holds the node-wide staging lock."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from ranged_copy import copy_files, destination, sha, stamp


def source_matches(item):
    # NAS mount device numbers are host-local. The remaining identity is pinned;
    # the copy and cache receipt additionally bind the worker's full stat tuple.
    return stamp(item["source"])[1:] == item["source_stat"][1:]


def write(path, value):
    with path.open("x") as out:
        json.dump(value, out, sort_keys=True, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def copy_unhashed(root, item, progress):
    """Hash the original stream once, then independently hash the local copy."""
    source = Path(item["source"])
    assert source_matches(item)
    worker_source_stat = stamp(source)
    dest = destination(root, item["relative"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    digest = hashlib.sha256()
    copied, start, last = 0, time.monotonic(), time.monotonic()
    with source.open("rb") as incoming, partial.open("xb") as outgoing:
        for block in iter(lambda: incoming.read(8 << 20), b""):
            outgoing.write(block)
            digest.update(block)
            copied += len(block)
            if time.monotonic() - last >= 15:
                last = time.monotonic()
                progress({"state": "checkpoint-copying", "copied_bytes": copied,
                          "total_bytes": item["bytes"], "elapsed_s": last - start,
                          "mib_s": copied / (last - start) / (1 << 20), "read_workers": 1})
        outgoing.flush()
        os.fsync(outgoing.fileno())
    assert copied == item["bytes"] and stamp(source) == worker_source_stat
    actual = digest.hexdigest()
    assert sha(partial) == actual
    assert stamp(source) == worker_source_stat
    partial.chmod(0o444)
    os.link(partial, dest)
    partial.unlink()
    return dict(relative=item["relative"], source=item["source"], bytes=copied,
                sha256=actual, stat=stamp(dest), source_stat=item["source_stat"],
                worker_source_stat=worker_source_stat,
                hash_method="source-stream-sha256-and-independent-local-sha256")


def stage(manifest_path, expected_sha, cache_root, progress, reserve_bytes=100 << 30, check_local=True):
    manifest_path, cache_root = Path(manifest_path), Path(cache_root)
    assert sha(manifest_path) == expected_sha
    manifest = json.loads(manifest_path.read_text())
    files = manifest["files"]
    cache_root.mkdir(parents=True, exist_ok=True)
    if check_local:
        fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(cache_root)], text=True).strip()
        assert fs in ("ext4", "xfs", "overlay", "btrfs"), "worker-local disk required"
    target = cache_root / expected_sha
    for item in files:
        assert source_matches(item)
    if target.exists():
        receipt = json.loads((target / "verified.json").read_text())
        assert receipt["manifest_sha256"] == expected_sha
        assert len(receipt["files"]) == len(files)
        pinned = {i["relative"]: i for i in files}
        for row in receipt["files"]:
            item = pinned[row["relative"]]
            assert stamp(target / row["relative"]) == row["stat"]
            assert row["bytes"] == item["bytes"] and row["source_stat"] == item["source_stat"]
            assert stamp(item["source"]) == row["worker_source_stat"]
            if item.get("sha256"):
                assert row["sha256"] == item["sha256"]
        progress({"state": "verified-cache-reused", "files": len(files), "bytes": manifest["bytes"]})
        return target
    assert shutil.disk_usage(cache_root).free >= manifest["bytes"] + reserve_bytes
    target.mkdir()
    known = [i for i in files if i.get("sha256")]
    unknown = [i for i in files if not i.get("sha256")]
    assert all(i["relative"].endswith(".safetensors") for i in unknown)
    rows = copy_files(target, known, workers=8, hash_workers=2, progress=progress)
    lookup = {i["relative"]: i for i in known}
    for row in rows:
        row["source_stat"] = lookup[row["relative"]]["source_stat"]
        row["worker_source_stat"] = stamp(row["source"])
    for item in unknown:
        rows.append(copy_unhashed(target, item, progress))
    for item in files:
        assert source_matches(item)
    write(target / "verified.json", {"manifest_sha256": expected_sha, "files": rows,
                                    "bytes": manifest["bytes"], "status": "passed"})
    return target
