"""One-shot release of six targeted retries. Never invoke the consumed dispatcher."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import traceback
from ranged_copy import sha, stamp

os.umask(0o077)
HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed")
ID = "2026-10-14-p1b-e11-factorial-1p7b"
HEAD = "b9cc0fa8649cf1719403fd80a2ed763f488cd7aa"
OLD = ROOT / "setup" / ID / "formal-eval-parallel-20261020-a01"
REPO = ROOT.parent / "small-vlm-launch-pr73-approved-a01"


def at():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    with Path(p).open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def freeze():
    assert not (ROOT / "setup/STOP").exists() and not (HERE / "STOP").exists()
    assert subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() == HEAD
    assert not subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True).strip()
    for n, h in read(HERE / "pins.json").items():
        assert sha(HERE / n) == h


def submit(cfg, name, worker, gpu=1, cpu=8, memory=128000, seconds=36180):
    freeze()
    control = HERE / "jobs" / name
    control.mkdir()
    cfg.update(control=str(control), sources=read(HERE / "pins.json"))
    path = HERE / "configs" / (name + ".json")
    write(path, cfg)
    launch = read(OLD / "launch-template.json")
    launch["caption"] = launch["jobDefVersion"]["name"] = "small_vlm_pr73_" + name.replace("-", "_") + "_20261020"
    role = launch["jobDefVersion"]["resource"]["arnoldConfig"]["roles"][0]
    role.update(gpu=gpu, cpu=cpu, memory=memory)
    launch["jobRunParams"]["entrypointFullScript"] = (
        "#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\numask 077\n"
        f"test \"$(sha256sum '{HERE}/{worker}' | cut -d' ' -f1)\" = '{sha(HERE/worker)}'\n"
        f"exec timeout --signal=TERM --kill-after=180s {seconds}s /usr/bin/python3 "
        f"'{HERE}/{worker}' '{path}' > '{control}/native.private.log' 2>&1\n")
    lp = HERE / "launches" / (name + ".json")
    write(lp, launch)
    write(control / "submit-invoked.json", {"at": at(), "manifest_sha256": sha(lp),
                                          "config_sha256": sha(path), "automatic_retries": 0})
    try:
        result = subprocess.run(["/usr/local/bin/mlx", "job", "submitv2", "--path", str(lp)],
                                capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        write(control / "submission-unknown.json", {"at": at(), "error_class": "TimeoutExpired"})
        raise
    ids = set(re.findall(r"/development/instance/jobs/([0-9a-f]{16})", result.stdout + result.stderr))
    if result.returncode != 0 or len(ids) != 1:
        write(control / "submission-unknown.json", {
            "at": at(), "returncode": result.returncode, "job_ids": sorted(ids),
            "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
            "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest()})
        raise RuntimeError("submission unconfirmed; no retry")
    receipt = {"at": at(), "job_id": ids.pop(), "config_sha256": sha(path),
               "manifest_sha256": sha(lp), "arm": cfg["arm"], "step": cfg["step"],
               "kind": cfg["kind"], "gpus": gpu, "head": HEAD, "control": str(control)}
    write(control / "submission.json", receipt)
    with (HERE / "submissions.jsonl").open("a") as f:
        f.write(json.dumps(receipt) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(receipt), flush=True)
    return receipt


def main():
    write(HERE / "recovery-invoked.json", {"at": at(), "pid": os.getpid(), "planned": 6})
    freeze()
    assert read(HERE / "validation.json")["status"] == "passed"
    assert read(HERE / "meta-fixture.json")["metadata_only_restores_structure"] is True
    for folder in ("configs", "launches", "jobs", "manifests"):
        (HERE / folder).mkdir()
    original = read(ROOT / "setup/dedicated-resident8-a02/input-manifest.json")
    entry, = [r for r in original["files"] if "1.7b/" in r["relative"] and r["relative"].endswith("vision_distill_config.json")]
    assert sha(entry["source"]) == entry["sha256"] == "e92bf3d7aa0b65a2f185afcc7dbf7724c9860a66d690dd41b0f54af2c53f49ba"
    row = dict(entry, relative="vision_distill_config.json", source_stat=stamp(entry["source"]))
    mp = HERE / "manifests/stage1.json"
    write(mp, {"files": [row], "bytes": row["bytes"], "head": HEAD})
    results = []
    for step, part in [(22667, "captions"), (22667, "scores")] + [(s, "milestone") for s in [1000, 2500, 5000, 10000]]:
        oldname = f"x-dist-s42-{step}-{part}-a01"
        cfg = read(OLD / "configs" / (oldname + ".json"))
        prev = OLD / "jobs" / oldname / "worker/completion.json"
        terminal = read(prev)
        assert terminal["status"] == "failed" and terminal["exit_code"] == 2 and terminal["child_exit_code"] == 1
        assert terminal["head"] == HEAD
        assert not (prev.parent / "outputs.json").exists()
        assert sha(Path(cfg["checkpoint"]) / "config.json") == "4d804acf02794ab12be818e7086e85c33e4c67bd9f2b6f97e880b3a3c16aa026"
        for m in cfg["manifests"].values():
            assert sha(m["path"]) == m["sha256"]
        cfg["manifests"]["stage1"] = {"path": str(mp), "sha256": sha(mp)}
        cfg["output"] += "-recovery-a02"
        assert not Path(cfg["output"]).exists()
        cfg["recovery_of"] = {"status": "failed", "completion": str(prev), "completion_sha256": sha(prev),
                              "job_id": read(prev.parent.parent / "submission.json")["job_id"],
                              "cause": "missing pinned Stage-1 structure manifest in standalone eval package"}
        results.append(submit(cfg, oldname[:-3] + "a02", "eval_worker.py"))
    write(HERE / "recovery-dispatch-completion.json", {"at": at(), "status": "passed", "submitted": 6,
                                                      "automatic_retries": 0, "jobs": results})


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        write(HERE / "recovery-dispatch-error.json", {
            "at": at(), "error_class": type(e).__name__,
            "frames": [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                       for f in traceback.extract_tb(e.__traceback__)]})
        raise SystemExit(2)
