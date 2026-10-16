#!/usr/bin/env python3
"""Publish PR43's create-only gate after actual Smoke1 a02 setup evidence passes.

Run explicitly on the submission host after review, with the unchanged reviewed
small-vlm-submit-smoke4-resume-first-a02.py beside this file. Its pinned validator
is imported, never its submission main(). This publisher does not submit jobs,
wait for evidence, load credentials, stage data, or run models. The launch checkout
remains frozen at 66f28f1 even if these external controllers are committed later.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

os.umask(0o077)
sys.dont_write_bytecode = True
VALIDATOR_NAME = "small-vlm-submit-smoke4-resume-first-a02.py"
VALIDATOR_SHA = "56d5013f97604b1092ef08980dfd38408895f4518135a8d40319ae746a6f615a"
APPROVAL_SHA = "28052d32f7c1bbcd728720c5a1353e274fd2493d39a205676ab01357fc1a5f59"
FROZEN = "66f28f1b422a778b33faa98cfbe104203faf7d62"
RECORDED = "9a941f44a89e3df9f6ae67d3e697fc73381eedab"
CORE = "8adf5a5b585891cbe1b07426694882eeb29830a4"
RUNTIME = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
EXPERIMENT = "2026-10-14-seed-smoke-resume"
BASE = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai")
SCRATCH = BASE / "small-vlm-seed"
REPO = BASE / "small-vlm-launch-smoke4-a02"
GATE = SCRATCH / "setup" / EXPERIMENT / "a02" / "prelaunch-gate.json"
APPROVAL = REPO / "experiments" / EXPERIMENT / "setup/evidence/approval-sync.json"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def vacant_gate():
    require(not GATE.exists() and not GATE.is_symlink(), "root gate already exists")


def load_validator():
    path = Path(__file__).resolve().with_name(VALIDATOR_NAME)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == VALIDATOR_SHA,
            "reviewed submission validator changed")
    spec = importlib.util.spec_from_file_location("reviewed_smoke4_submission_validator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Definitions only: the guarded submission main is not called.
    require(module.FROZEN == FROZEN and module.RECORDED == RECORDED and module.CORE == CORE
            and module.RUNTIME == RUNTIME and module.REPO == REPO and module.GATE == GATE
            and module.EXPERIMENT == EXPERIMENT and module.ATTEMPT == "smoke4-resume-first-a02",
            "reviewed validator identity")
    return module


def approval_evidence(validator):
    require(validator.sha(APPROVAL) == APPROVAL_SHA, "frozen actual approval evidence changed")
    value = validator.read(APPROVAL)
    comment = value.get("approval_comment", {})
    sync = value.get("sync", {})
    allowed = value.get("allowed_change_check", {})
    require(value.get("schema") == "small-vlm-approval-audit/v1" and value.get("status") == "passed"
            and value.get("pr") == "https://github.com/leo1oel/small-vlm/pull/43"
            and value.get("runner") == "seed" and value.get("approved_core") == CORE
            and value.get("recorded_commit") == RECORDED and "exp:approved" in value.get("labels", [])
            and comment.get("author") == "leo1oel" and CORE in comment.get("body", "")
            and comment.get("url") == "https://github.com/leo1oel/small-vlm/pull/43#issuecomment-6175656424"
            and sync.get("exit_code") == 0
            and sync.get("command") == "VLM_RUNNER=seed uv run --no-project --with pyyaml python devtools/experiments.py sync --no-linear --no-wandb"
            and ("commit " + RECORDED + " (approved PR head)") in sync.get("stdout", "")
            and allowed.get("exit_code") == 0 and allowed.get("stdout") == "",
            "actual captain approval and sync identity")
    require(not validator.git(REPO, "diff", "--name-only", CORE, RECORDED, "--", ".",
                              ":!experiments", ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"),
            "recorded approved core changed")
    return {"status": value["status"], "recorded_commit": value["recorded_commit"],
            "evidence": [{"path": str(APPROVAL), "sha256": validator.sha(APPROVAL)}, validator.retry_evidence()]}


def prepare(validator):
    vacant_gate()
    validator.unspent()
    validator.frozen(REPO, FROZEN)
    approval = approval_evidence(validator)
    refs = {}
    # Refuse missing/unfinished checks before constructing any proposed passing gate.
    for key, (attempt, _native, _manifest, _manifest_sha) in validator.UPSTREAM.items():
        path = SCRATCH / "setup" / attempt / "worker/completion.json"
        value = validator.read(path)
        require(value.get("status") == "passed" and value.get("exit_code") == 0,
                "actual Smoke1 setup completion has not passed")
        refs[key] = {"path": str(path), "sha256": validator.sha(path)}
    setup = validator.read(validator.SMOKE1_SETUP)
    require(setup.get("schema") == "small-vlm-merlin-smoke1-prelaunch/v1"
            and setup.get("status") == "passed" and setup.get("approved_commit") == validator.RUNTIME_CORE
            and setup.get("runtime_sha256") == RUNTIME,
            "actual newly released Smoke1 prelaunch gate is missing or mismatched")
    candidate = {
        "schema": "small-vlm-merlin-smoke4-prelaunch/v1", "status": setup["status"],
        "approved_commit": CORE, "launch_commit": FROZEN, "runtime_sha256": RUNTIME,
        "data_receipt_sha256": validator.sha(validator.DATA), "output_root": str(validator.RUN_ROOT),
        **refs,
        "smoke1_setup_gate": {"path": str(validator.SMOKE1_SETUP),
                              "sha256": validator.sha(validator.SMOKE1_SETUP)},
        "approval_sync": approval,
    }
    payload = encoded(candidate)
    candidate_sha = hashlib.sha256(payload).hexdigest()
    real_read, real_sha = validator.read, validator.sha

    def virtual_read(path):
        if Path(path) == GATE:
            # Return a copy: the candidate is input, not an on-disk passing attestation.
            return json.loads(payload)
        return real_read(path)

    def virtual_sha(path):
        return candidate_sha if Path(path) == GATE else real_sha(path)

    validator.read, validator.sha = virtual_read, virtual_sha
    try:
        # The existing reviewed validator rechecks actual native submissions, every
        # linked source/artifact hash and exact frozen PR43 core/manifest/runtime.
        # It then executes native_smoke4.py's exact prior_gate block in memory,
        # capturing its output; no worker directory or submission is created.
        checked = validator.validate()
    finally:
        validator.read, validator.sha = real_read, real_sha
    require(checked.get("gate_path") == str(GATE) and checked.get("gate_sha256") == candidate_sha
            and checked.get("approval_sync") == approval, "frozen worker gate validation result")
    for path in list(validator.observed):
        validator.sha(path)
    validator.frozen(REPO, FROZEN)
    validator.unspent()
    vacant_gate()
    return payload


def publish(validator, payload):
    # Publish one fully written private inode atomically, never replace a gate.
    vacant_gate()
    validator.unspent()
    GATE.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".prelaunch-gate.pending-", dir=GATE.parent)
    pending = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        vacant_gate()
        validator.unspent()
        os.link(pending, GATE)
        descriptor = os.open(GATE.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        pending.unlink(missing_ok=True)  # Only this process's temporary inode name.


def main():
    try:
        validator = load_validator()
        payload = prepare(validator)
        publish(validator, payload)
    except Exception as error:
        raise SystemExit("PR43 gate refused or publication incomplete (" + type(error).__name__
                         + "); inspect actual evidence and gate path before any manual retry") from None
    print(json.dumps({"status": "gate_published", "gate_path": str(GATE),
                      "gate_sha256": hashlib.sha256(payload).hexdigest(),
                      "launch_commit": FROZEN, "recorded_commit": RECORDED,
                      "validator_sha256": VALIDATOR_SHA, "approval_sha256": APPROVAL_SHA},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
