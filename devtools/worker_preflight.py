"""Check, on a worker, that the job's directories support what the code does in them.

A probe on the login node says nothing about a worker's mounts: the seed runner's
login-side `flock` probe passed while worker NAS raised ENOSYS on `flock`, and a
compiled helper (Triton, Inductor, torch extensions) would not load from NAS. So this
runs inside a job, with the job's environment (`devtools/cluster_env.sh`), on each
directory the job writes:

  flock     fcntl.flock on a file there (filelock and Energon's download lock use it)
  mkdir     an atomic mkdir lock (`DirLock`), which works where flock does not
  compiled  a compiled extension copied there loads (what Triton and Inductor do)

  python devtools/worker_preflight.py [--out FILE] [DIR ...]

Without DIRs it checks the scratch, runs and cache directories the environment names.
It prints one line per directory and check and ends with `worker-preflight: ok`, or
`worker-preflight: STOP (...)` and exit status 1 when a directory cannot hold what the
job puts there: a cache directory that cannot load compiled helpers or (the MSC cache)
cannot flock. Set `VLM_LOCAL_CACHE` in the cluster profile to move the compiled-helper
caches to worker-local disk (docs/clusters/TEMPLATE.md). `devtools/campaign_preflight.py`
runs the same probe as part of the campaign preflight.

`DirLock` is the lock for shared state under scratch: it needs only an atomic mkdir.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# Environment variables naming the directories a job writes, and what each must support.
# Compiled-helper caches must load what they hold; the MSC cache is locked with flock.
DIRECTORIES: dict[str, tuple[str, ...]] = {
    "VLM_SCRATCH": ("mkdir",),
    "VLM_RUNS_ROOT": ("mkdir",),
    "MSC_CACHE_DIR": ("flock", "mkdir"),
    "TRITON_CACHE_DIR": ("compiled",),
    "TORCHINDUCTOR_CACHE_DIR": ("compiled",),
    "TORCH_EXTENSIONS_DIR": ("compiled",),
    "CUDA_CACHE_PATH": ("compiled",),
    "XDG_CACHE_HOME": ("compiled",),
    "TMPDIR": ("compiled",),
}
CHECKS = ("flock", "mkdir", "compiled")
# Where the launchers put a cache the environment leaves unset (devtools/train_campaign.slurm).
FALLBACKS = {
    "TRITON_CACHE_DIR": "{VLM_SCRATCH}/cache/triton",
    "TORCHINDUCTOR_CACHE_DIR": "{VLM_SCRATCH}/cache/inductor",
}


class LockTimeout(TimeoutError):
    """Another owner held the lock for the whole timeout; it is left in place."""


class Stopped(RuntimeError):
    """A STOP file asked the job to stop before or while it held the lock."""


class DirLock:
    """A lock that needs only an atomic mkdir, for filesystems without flock.

    The seed runner's design (SMA-10): poll mkdir until `timeout`, then raise without
    touching the other owner's lock, since a lock that looks stale may belong to a live
    job on another node; refuse when any of `stops` exists, before and after acquiring;
    write an owner token, and release only when the token is still ours. A lock left by
    a killed job stays until someone checks that job is gone and removes it by hand.
    """

    def __init__(
        self,
        path: Path | str,
        timeout: float = 120.0,
        poll: float = 0.25,
        stops: Iterable[Path | str] = (),
    ):
        self.path = Path(path)
        self.timeout = timeout
        self.poll = poll
        self.stops = [Path(stop) for stop in stops]
        self.owner = {
            "token": uuid.uuid4().hex,
            "host": os.uname().nodename,
            "pid": os.getpid(),
            "job": os.environ.get("SLURM_JOB_ID") or os.environ.get("VLM_JOB_ID"),
        }

    def _check_stops(self) -> None:
        stopped = [str(stop) for stop in self.stops if stop.exists()]
        if stopped:
            raise Stopped(f"STOP requested ({', '.join(stopped)}); not taking {self.path}")

    def acquire(self) -> None:
        end = time.monotonic() + self.timeout
        while True:
            self._check_stops()
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                if time.monotonic() >= end:
                    raise LockTimeout(
                        f"{self.path} stayed locked for {self.timeout:g} s (owner: "
                        f"{self._read_owner()}); a stale lock is never removed automatically"
                    ) from None
                time.sleep(self.poll)
        with (self.path / "owner.json").open("x") as handle:
            json.dump(self.owner, handle)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            self._check_stops()
        except Stopped:
            self.release()
            raise

    def _read_owner(self) -> Any:
        try:
            return json.loads((self.path / "owner.json").read_text())
        except (OSError, ValueError):
            return "unknown"

    def release(self) -> None:
        if self._read_owner() != self.owner:
            raise RuntimeError(f"{self.path} changed owner while held; leaving it as evidence")
        (self.path / "owner.json").unlink()
        self.path.rmdir()

    def __enter__(self) -> DirLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def _error(error: OSError) -> str:
    """An OSError as its errno name and class, e.g. "ENOSYS (OSError)"."""
    name = errno.errorcode.get(error.errno or 0, "")
    return f"{name} ({type(error).__name__})" if name else type(error).__name__


def probe_flock(directory: Path) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".preflight-flock-") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError as error:
            return False, f"flock failed: {_error(error)}"
    return True, "flock works"


def probe_mkdir(directory: Path) -> tuple[bool, str]:
    path = directory / f".preflight-lock-{uuid.uuid4().hex}"
    try:
        path.mkdir()
        try:
            path.mkdir()
        except FileExistsError:
            return True, "atomic mkdir lock works"
        finally:
            path.rmdir()
    except OSError as error:
        return False, f"mkdir lock failed: {_error(error)}"
    return False, "a second mkdir of the same directory succeeded"


# Small compiled extensions to copy and load, smallest first: the venv's (Jinja's
# markupsafe, psutil), then the interpreter's own, whichever this install has.
EXTENSIONS = ("markupsafe._speedups", "psutil._psutil_linux", "_json", "_bisect", "_struct")


def _compiled_extension() -> Path | None:
    """A small compiled extension of this interpreter or venv, to copy and load."""
    for name in EXTENSIONS:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        if spec is not None and spec.origin and spec.origin.endswith(".so"):
            return Path(spec.origin)
    return None


def probe_compiled(directory: Path) -> tuple[bool, str]:
    source = _compiled_extension()
    if source is None:
        return True, "no compiled extension to copy; not checked"
    target = directory / f".preflight-{uuid.uuid4().hex}{source.suffix}"
    try:
        shutil.copyfile(source, target)
        ctypes.CDLL(str(target))
    except OSError as error:
        detail = _error(error) if error.errno else type(error).__name__
        return False, f"a compiled helper did not load: {detail}"
    finally:
        target.unlink(missing_ok=True)
    return True, "compiled helpers load"


PROBES = {"flock": probe_flock, "mkdir": probe_mkdir, "compiled": probe_compiled}


def probe(directory: Path, required: Iterable[str] = ()) -> dict[str, Any]:
    """Run every check on one directory; `required` ones gate.

    A missing directory is created for the checks and removed again, with the parents
    this created, so the probe leaves the filesystem as it found it.
    """
    required = tuple(required)
    entry: dict[str, Any] = {"path": str(directory), "required": list(required), "checks": {}}
    created = [d for d in (directory, *directory.parents) if not d.exists()]
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        entry["error"] = f"cannot create: {_error(error)}"
        entry["ok"] = False
        return entry
    try:
        for check in CHECKS:
            try:
                ok, detail = PROBES[check](directory)
            except OSError as error:  # e.g. the directory refuses new files
                ok, detail = False, f"{check} probe failed: {_error(error)}"
            entry["checks"][check] = {"ok": ok, "detail": detail}
        statvfs = os.statvfs(directory)
        entry["noexec"] = bool(statvfs.f_flag & getattr(os, "ST_NOEXEC", 0))
    finally:
        for made in created:
            made.rmdir()
    entry["ok"] = all(entry["checks"][check]["ok"] for check in required)
    return entry


def probe_environment(env: dict[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Probe each directory the environment names in DIRECTORIES."""
    env = dict(os.environ) if env is None else env
    paths = {name: env.get(name, "") for name in DIRECTORIES}
    for name, fallback in FALLBACKS.items():
        if not paths[name] and env.get("VLM_SCRATCH"):
            paths[name] = fallback.format(VLM_SCRATCH=env["VLM_SCRATCH"])
    return {name: probe(Path(path), DIRECTORIES[name]) for name, path in paths.items() if path}


def report(results: dict[str, dict[str, Any]]) -> int:
    failed = []
    for name, entry in results.items():
        if "error" in entry:
            print(f"STOP {name} {entry['path']}: {entry['error']}")
            failed.append(name)
            continue
        for check, outcome in entry["checks"].items():
            gating = check in entry["required"]
            mark = "ok  " if outcome["ok"] else ("STOP" if gating else "note")
            print(f"{mark} {name} {check}: {outcome['detail']} ({entry['path']})")
        if not entry["ok"]:
            failed.append(name)
    if failed:
        print(f"worker-preflight: STOP ({', '.join(failed)})")
        return 1
    print("worker-preflight: ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dirs", nargs="*", type=Path, help="directories (default: from env)")
    parser.add_argument("--out", type=Path, help="also write the results as JSON here")
    args = parser.parse_args(argv)
    if args.dirs:
        results = {str(d): probe(d, CHECKS) for d in args.dirs}
    else:
        results = probe_environment()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return report(results)


if __name__ == "__main__":
    sys.exit(main())
