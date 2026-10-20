"""Finite release of exactly the 30 approved PR73 GPU evaluation units.

Only new native submissions are made. No training, retries, PR writes or scheduling
automations are modified. Read-only dependency checks use public receipts.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import traceback
from ranged_copy import sha, stamp

os.umask(0o077)
ROOT = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed")
HERE = Path(__file__).resolve().parent
REPO = ROOT.parent / "small-vlm-launch-pr73-approved-a01"
HEAD = "b9cc0fa8649cf1719403fd80a2ed763f488cd7aa"
ID = "2026-10-14-p1b-e11-factorial-1p7b"
ARMS = ["n-none", "n-dist", "x-none", "x-dist", "x-sig"]
A02 = ROOT / "setup/dedicated-resident8-a02"
RUNROOT = ROOT / "runs" / ID


def at():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as out:
        json.dump(value, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def stopped():
    assert not (ROOT / "setup/STOP").exists() and not (HERE / "STOP").exists()


def freeze():
    assert subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() == HEAD
    subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD"], check=True, timeout=30)
    assert not subprocess.check_output(["git", "-C", str(REPO), "ls-files", "--others", "--exclude-standard"], text=True).strip()
    for name, digest in read(HERE / "pins.json").items():
        assert sha(HERE / name) == digest


def matrix():
    return [(arm, 22667, part) for arm in ARMS for part in ("captions", "scores")] + [
        (arm, step, "milestone") for arm in ARMS for step in (1000, 2500, 5000, 10000)]


def smoke_gate():
    summary = read(A02 / "all-smokes-passed.json")
    assert summary["formal_allowed"] is True and summary["count"] == 5
    assert sorted(r["arm"] for r in summary["results"]) == sorted(ARMS)
    for row in summary["results"]:
        worker = Path(row["control"]) / "worker"
        assert sha(worker / "completion.json") == row["completion_sha256"]
        assert sha(worker / "full-smoke-verification.json") == row["proof_sha256"]
        assert read(worker / "completion.json")["status"] == "passed"
        proof = read(worker / "full-smoke-verification.json")
        assert proof["status"] == "passed" and proof["formal_allowed"] is True


def record(path, relative, digest=None, weight=False):
    before = stamp(path)
    if not weight and digest is None:
        digest = sha(path)
    assert stamp(path) == before
    assert before[2] > 0
    return dict(source=str(path), relative=relative, bytes=before[2],
                sha256=digest, source_stat=before)


def manifest(name, files):
    path = HERE / "manifests" / (name + ".json")
    write(path, {"files": files, "bytes": sum(f["bytes"] for f in files), "head": HEAD,
                 "at": at(), "purpose": name})
    return {"path": str(path), "sha256": sha(path)}


def build_shared():
    pairs = []
    base = ROOT / "benchmarks"
    for name in ("paper-heldout-20261002-coco-val1000", "evalset-recap256"):
        pairs.extend((p, str(p.relative_to(base))) for p in sorted((base / name).rglob("*")) if p.is_file())
    cap = base / "CAPEval/data"
    pairs.extend((p, str(p.relative_to(base))) for p in sorted((cap / "image").rglob("*")) if p.is_file())
    pairs.append((cap / "checklist.jsonl", "CAPEval/data/checklist.jsonl"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        basic = list(pool.map(lambda row: record(*row), pairs))
    manifests = {"basic": manifest("basic", basic)}
    original = read(A02 / "input-manifest.json")
    hf = [record(Path(f["source"]), f["relative"], f["sha256"])
          for f in original["files"]
          if f["relative"].startswith("hf/") and "models--Qwen--Qwen3-0.6B/" not in f["relative"]]
    manifests["hf"] = manifest("hf", hf)
    im = ROOT / "datasets/imagenet"
    hashes = read(im / "imagenet100-50x50.sha256sums.json")
    assert len(hashes) == 10003
    manifests["imagenet"] = manifest("imagenet", [record(im / rel, rel, digest) for rel, digest in sorted(hashes.items())])
    prep = read(HERE / "data-prep-completion.json")
    assert prep["status"] == "passed"
    likelihood = []
    for command, name, count in (("pope", "pope-statements", 9000), ("sugarcrepe", "sugarcrepe", 7511)):
        folder = base / name
        data = read(folder / "manifest.json")
        receipt = read(HERE / f"data-{command}-completion.json")
        assert receipt["status"] == "passed" and sha(folder / "manifest.json") == receipt["manifest_sha256"]
        assert data["n_items"] == count
        likelihood.append(record(folder / "manifest.json", name + "/manifest.json", receipt["manifest_sha256"]))
        for key, digest in data["image_sha256"].items():
            image_name = key + ".jpg" if command == "pope" else key
            likelihood.append(record(folder / "images" / image_name, name + "/images/" + image_name, digest))
    manifests["likelihood"] = manifest("likelihood", likelihood)
    write(HERE / "shared-inputs.json", manifests)
    return manifests


def parent(arm):
    worker = A02 / "jobs" / f"pr73-full-train-{arm}-s42-a02" / "worker"
    path = worker / "completion.json"
    if not path.exists():
        return None
    done = read(path)
    assert done["status"] == "passed" and done["exit_code"] == 0 and done["head"] == HEAD
    proof = worker / "training-verification.json"
    assert read(proof)["status"] == "passed"
    return {"completion": str(path), "completion_sha256": sha(path),
            "proof": str(proof), "proof_sha256": sha(proof)}


def checkpoint_manifest(arm, step):
    cp = RUNROOT / arm / "1.7b/s42/cosine" / f"checkpoint-{step}"
    state = read(cp / "trainer_state.json")
    mark = read(cp / "checkpoint_complete.json")
    assert state["global_step"] == step and mark["global_step"] == step and mark["world_size"] == 8
    losses = [r for r in state["log_history"] if "loss" in r]
    assert losses and losses[-1]["step"] == step
    assert all(math.isfinite(r[k]) for r in losses for k in ("loss", "grad_norm"))
    names = ["model.safetensors", "config.json", "generation_config.json",
             "preprocessor_config.json", "processor_config.json", "tokenizer.json",
             "tokenizer_config.json", "chat_template.jinja", "trainer_state.json",
             "checkpoint_complete.json"]
    # The encoder-free X arms serialize their processor without a separate
    # image-encoder preprocessor file; preserve the actual checkpoint layout.
    if arm.startswith("x-") and not (cp / "preprocessor_config.json").exists():
        names.remove("preprocessor_config.json")
    if step == 22667:
        proof = read(A02 / "jobs" / f"pr73-full-train-{arm}-s42-a02" / "worker/training-verification.json")
        assert sha(cp / "trainer_state.json") == proof["trainer_state_sha256"]
        assert sha(cp / "checkpoint_complete.json") == proof["checkpoint_complete_sha256"]
        recorded = {row["name"]: row["stat"] for row in proof["checkpoint_files"]}
        for name in names:
            stat = (cp / name).stat()
            assert [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino] == recorded[name][:4]
    files = [record(cp / name, name, weight=name.endswith(".safetensors")) for name in names]
    return str(cp), manifest(f"checkpoint-{arm}-{step}", files)


def submit(arm, step, part, shared, cp, cpmanifest, proof):
    stopped()
    freeze()
    name = f"{arm}-s42-{step}-{part}-a01"
    control = HERE / "jobs" / name
    control.mkdir()
    parts = {k: v for k, v in shared.items() if k in ("basic", "hf")}
    parts["checkpoint"] = cpmanifest
    if part != "captions":
        parts["imagenet"] = shared["imagenet"]
    if part == "scores":
        parts["likelihood"] = shared["likelihood"]
    out = RUNROOT / "eval" / (f"{arm}-s42" if step == 22667 else f"{arm}-s42-{step}") / part
    assert not out.exists()
    cfg = dict(pr=73, experiment=ID, head=HEAD, repo=str(REPO), control=str(control),
               kind=part, arm=arm, seed=42, step=step, gpus=1, cpus=8, timeout_seconds=36000,
               checkpoint=cp, output=str(out), manifests=parts, parent=proof,
               sources=read(HERE / "pins.json"))
    config = HERE / "configs" / (name + ".json")
    write(config, cfg)
    launch = read(HERE / "launch-template.json")
    jobname = f"small_vlm_pr73_eval_{arm.replace('-', '_')}_s42_{step}_{part}_20261020_a01"
    launch["caption"] = launch["jobDefVersion"]["name"] = jobname
    role = launch["jobDefVersion"]["resource"]["arnoldConfig"]["roles"][0]
    role.update(gpu=1, cpu=8, memory=128000)
    launch["jobRunParams"]["entrypointFullScript"] = (
        "#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\numask 077\n"
        f"test \"$(sha256sum '{HERE}/eval_worker.py' | cut -d' ' -f1)\" = '{sha(HERE / 'eval_worker.py')}'\n"
        f"exec timeout --signal=TERM --kill-after=180s 36180s /usr/bin/python3 '{HERE}/eval_worker.py' '{config}' > '{control}/native.private.log' 2>&1\n")
    path = HERE / "launches" / (name + ".json")
    write(path, launch)
    write(control / "submit-invoked.json", {"at": at(), "manifest_sha256": sha(path),
                                           "config_sha256": sha(config), "automatic_retries": 0})
    # Never persist or print raw CLI stdout/stderr, which may contain platform metadata.
    try:
        result = subprocess.run(["/usr/local/bin/mlx", "job", "submitv2", "--path", str(path)],
                                capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        write(control / "submission-unknown.json", {"at": at(), "error_class": "TimeoutExpired"})
        raise
    ids = set(re.findall(r"/development/instance/jobs/([0-9a-f]{16})", result.stdout + result.stderr))
    if result.returncode != 0 or len(ids) != 1:
        write(control / "submission-unknown.json", {
            "at": at(), "returncode": result.returncode, "unique_job_ids": sorted(ids),
            "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
            "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest()})
        raise RuntimeError("native submission not confirmed; never retry automatically")
    job = ids.pop()
    receipt = dict(at=at(), job_id=job, config_sha256=sha(config), manifest_sha256=sha(path),
                   arm=arm, step=step, kind=part, gpus=1, head=HEAD, control=str(control))
    write(control / "submission.json", receipt)
    with (HERE / "submissions.jsonl").open("a") as log:
        log.write(json.dumps(receipt) + "\n")
        log.flush()
        os.fsync(log.fileno())
    return receipt


def main():
    write(HERE / "dispatcher-invoked.json", {"at": at(), "pid": os.getpid(), "planned_gpu_jobs": 30,
                                           "gpus_per_job": 1, "old_8gpu_cap_removed_by_user": True,
                                           "no_training_submissions": True, "automatic_retries": 0})
    stopped()
    freeze()
    assert read(HERE / "validation.json")["status"] == "passed"
    smoke_gate()
    for folder in ("jobs", "configs", "launches", "manifests"):
        (HERE / folder).mkdir()
    shared = build_shared()
    pending = matrix()
    assert len(pending) == len(set(pending)) == 30
    submitted, checkpoint_pins = [], {}
    until = time.monotonic() + 21600
    while pending:
        stopped()
        assert time.monotonic() < until, "dependency deadline"
        for unit in pending[:]:
            arm, step, part = unit
            proof = parent(arm)
            if proof is None:
                continue
            key = arm, step
            if key not in checkpoint_pins:
                checkpoint_pins[key] = checkpoint_manifest(arm, step)
            cp, pinned = checkpoint_pins[key]
            submitted.append(submit(arm, step, part, shared, cp, pinned, proof))
            pending.remove(unit)
        snap = {"at": at(), "submitted": len(submitted), "pending_dependencies": pending,
                "planned": 30, "automatic_retries": 0}
        tmp = HERE / "dispatch-status.tmp"
        tmp.write_text(json.dumps(snap, indent=2) + "\n")
        tmp.replace(HERE / "dispatch-status.json")
        if pending:
            time.sleep(30)
    write(HERE / "dispatcher-completion.json", {"at": at(), "status": "passed",
                                               "submitted": len(submitted), "job_ids": [r["job_id"] for r in submitted]})


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        write(HERE / "dispatcher-error.json", {
            "at": at(), "error_class": type(exc).__name__, "errno": getattr(exc, "errno", None),
            "frames": [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                       for f in traceback.extract_tb(exc.__traceback__)]})
        raise SystemExit(2)
