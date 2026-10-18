"""The worker filesystem preflight and the mkdir lock, with injected filesystem faults."""

import errno
import json
import threading
import time

import pytest
import worker_preflight
from campaign_preflight import check
from worker_preflight import DirLock, LockTimeout, Stopped, probe, probe_environment, report


def test_a_local_directory_passes_every_check(tmp_path, capsys):
    entry = probe(tmp_path / "cache", worker_preflight.CHECKS)
    assert entry["ok"] and all(c["ok"] for c in entry["checks"].values())
    assert not (tmp_path / "cache").exists()  # created for the probe, then removed
    assert report({"TRITON_CACHE_DIR": entry}) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "worker-preflight: ok"


def _no_flock(*args):
    raise OSError(errno.ENOSYS, "Function not implemented")


def test_nas_without_flock_stops_only_where_flock_is_needed(tmp_path, monkeypatch, capsys):
    # The seed runner's worker NAS: flock raises ENOSYS though the login node's worked.
    monkeypatch.setattr(worker_preflight.fcntl, "flock", _no_flock)
    env = {"VLM_RUNS_ROOT": str(tmp_path / "runs"), "MSC_CACHE_DIR": str(tmp_path / "msc")}
    results = probe_environment(env)
    assert results["VLM_RUNS_ROOT"]["ok"]  # its lock is the mkdir lock
    assert not results["MSC_CACHE_DIR"]["ok"]
    assert "ENOSYS" in results["MSC_CACHE_DIR"]["checks"]["flock"]["detail"]
    assert report(results) == 1
    out = capsys.readouterr().out
    assert "note VLM_RUNS_ROOT flock: flock failed: ENOSYS" in out
    assert out.splitlines()[-1] == "worker-preflight: STOP (MSC_CACHE_DIR)"


def test_a_cache_that_cannot_load_compiled_helpers_stops(tmp_path, monkeypatch):
    # Smoke 1: a compiled helper would not load from worker NAS.
    def refuse(path):
        raise OSError(errno.EPERM, f"failed to map segment from shared object: {path}")

    monkeypatch.setattr(worker_preflight.ctypes, "CDLL", refuse)
    results = probe_environment({"VLM_SCRATCH": str(tmp_path)})
    # Unset, the campaign launcher's defaults under scratch are what the job would use.
    assert set(results) == {"VLM_SCRATCH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"}
    assert results["TRITON_CACHE_DIR"]["path"] == str(tmp_path / "cache/triton")
    assert not results["TRITON_CACHE_DIR"]["ok"] and results["VLM_SCRATCH"]["ok"]
    assert "EPERM" in results["TRITON_CACHE_DIR"]["checks"]["compiled"]["detail"]
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_the_campaign_preflight_stops_on_a_worker_filesystem_problem(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_preflight.fcntl, "flock", _no_flock)
    facts = {"worker_fs": probe_environment({"MSC_CACHE_DIR": str(tmp_path)})}
    (result,) = [r for r in check(facts) if r.name == "worker filesystem"]
    assert not result.ok and "MSC_CACHE_DIR" in result.detail
    facts = {"worker_fs": probe_environment({"VLM_RUNS_ROOT": str(tmp_path)})}
    assert [r.ok for r in check(facts) if r.name == "worker filesystem"] == [True]


def test_the_lock_serializes_and_never_removes_another_owners_lock(tmp_path):
    path = tmp_path / ".plan.lock"
    order = []
    with DirLock(path):
        held = json.loads((path / "owner.json").read_text())
        with pytest.raises(LockTimeout, match="never removed"):
            DirLock(path, timeout=0.05, poll=0.01).acquire()
        assert json.loads((path / "owner.json").read_text()) == held

        def second():
            with DirLock(path, timeout=5, poll=0.01):
                order.append("second")

        thread = threading.Thread(target=second)
        thread.start()
        time.sleep(0.05)
        order.append("first")
    thread.join()
    assert order == ["first", "second"] and not path.exists()


def test_the_lock_refuses_after_a_stop_and_keeps_a_changed_owner(tmp_path):
    stop = tmp_path / "STOP"
    stop.touch()
    with pytest.raises(Stopped):
        DirLock(tmp_path / ".lock", stops=[stop]).acquire()
    assert not (tmp_path / ".lock").exists()
    stop.unlink()
    lock = DirLock(tmp_path / ".lock")
    lock.acquire()
    (tmp_path / ".lock/owner.json").write_text('{"token": "someone else"}')
    with pytest.raises(RuntimeError, match="changed owner"):
        lock.release()
    assert (tmp_path / ".lock").is_dir()
