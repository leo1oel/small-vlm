#!/usr/bin/env python3
"""Submit only PR43's first four-GPU resume-check after actual published gates pass.

Preparation artifact: execute explicitly on 63662 only after root review. Missing
evidence refuses immediately; a spent or uncertain submission is never retried.
"""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

os.umask(0o077)
sys.dont_write_bytecode = True
FROZEN = "66f28f1b422a778b33faa98cfbe104203faf7d62"
RECORDED = "9a941f44a89e3df9f6ae67d3e697fc73381eedab"
CORE = "8adf5a5b585891cbe1b07426694882eeb29830a4"
RUNTIME_CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
RUNTIME = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
LOCK = "47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560"
MANIFEST_SHA = "99dce5d7b5209adbc8e3c0a30421c492d0e9c77f909d1589cf2a6acd96999c30"
HELPER_SHA = "54d71fda754a5e54c9b647ab7d0ab121f22297af26f7c11cc5af26abd1b22ed2"
SMOKE1_FROZEN = "1bc1637e464ea0a835fafa54a9d5ed2c86790cf8"
SMOKE1_JOB = "4d8253a5de242374"
EXPERIMENT = "2026-10-14-seed-smoke-resume"
ATTEMPT = "smoke4-resume-first-a02"
BASE = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai")
SCRATCH = BASE / "small-vlm-seed"
REPO = BASE / "small-vlm-launch-smoke4-a02"
SETUP = REPO / "experiments" / EXPERIMENT / "setup"
EXPERIMENT_ROOT = SCRATCH / "setup" / EXPERIMENT / "a02"
ROOT = EXPERIMENT_ROOT / ATTEMPT
GATE = EXPERIMENT_ROOT / "prelaunch-gate.json"
RUN_ROOT = SCRATCH / "runs" / (EXPERIMENT + "-a02")
OUTPUT = RUN_ROOT / "resume-check/control/fp32/resume-check"
MANIFEST = SETUP / "merlin-smoke4-resume-first.yaml"
HELPER = SETUP / "native_smoke4.py"
DATA = SCRATCH / "datasets/encoder-recap-clean-v1/download-completion.json"
SMOKE1_SETUP = SCRATCH / "setup/smoke1-train-local-a02/prelaunch-gate.json"
SMOKE1_PREFIX = Path("experiments/2026-10-14-seed-onboarding-smoke/setup")
# Completion attempt, actual native allocation/submission attempt, manifest, hash.
UPSTREAM = {
    "smoke1_precheck": (
        "train-precheck-local-a02", "smoke1-local-allocation-a02",
        "merlin-smoke1-local-allocation.yaml",
        "c19965e3a1427ca5c84f0c9e1ca43d43d570913bb3c9a7b58b8fda757f4f9e8f"),
    "smoke1_four_image_eval": (
        "four-image-eval-a02", "four-image-eval-a02", "merlin-four-image-eval.yaml",
        "9541d31b045335ef06fe7c8efdf3b094b4846568ca1ce9a7aa96d6adb28ae2f2"),
    "smoke1_four_image_judge": (
        "four-image-judge-a02", "four-image-judge-a02", "merlin-four-image-judge.yaml",
        "2cf886706e6ef493be4e7be12de3a0b80a670a1044fec6073821d49770edabb1"),
}
RETRY_AUDIT = EXPERIMENT_ROOT / "approval-retry-a02.json"
RETRY_AUDIT_SHA = 'e2b51d756f79ba9d97b566d71b08c70f61c612e3bf97bdf1c4358092750dd454'
observed = {}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(8 << 20), b""):
            digest.update(part)
    value = digest.hexdigest()
    if path in observed:
        require(observed[path] == value, "evidence changed during validation")
    observed[path] = value
    return value


def read(path):
    sha(path)
    return json.loads(Path(path).read_text())


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL,
        timeout=30, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).strip()


def frozen(repo, head):
    require(git(repo, "rev-parse", "HEAD") == head, "frozen checkout HEAD")
    require(not git(repo, "status", "--porcelain", "--untracked-files=all"),
            "frozen checkout is not clean")


def unspent():
    require(not any(path.exists() for path in
                    (ROOT / "STOP", EXPERIMENT_ROOT / "STOP", EXPERIMENT_ROOT.parent / "STOP", SCRATCH / "setup/STOP")),
            "STOP requested")
    for name in ("submission-attempt.json", "submission.json", "submission.log",
                 "submission-error.json", "worker"):
        require(not (ROOT / name).exists(), "attempt already used")
    require(not OUTPUT.exists(), "resume-first output already exists")


def upstream_evidence(gate):
    require(gate["smoke1_setup_gate"]["path"] == str(SMOKE1_SETUP),
            "canonical a02 setup gate")
    jobs = {}
    for key, (attempt, native_attempt, manifest_name, manifest_sha) in UPSTREAM.items():
        path = SCRATCH / "setup" / attempt / "worker/completion.json"
        native_path = SCRATCH / "setup" / native_attempt / "submission.json"
        repo = BASE / ("small-vlm-launch-" + native_attempt)
        require(gate[key]["path"] == str(path) and gate[key]["sha256"] == sha(path),
                "canonical a02 completion hash")
        completed, submitted = read(path), read(native_path)
        frozen(repo, SMOKE1_FROZEN)
        require(sha(repo / SMOKE1_PREFIX / manifest_name) == manifest_sha,
                "upstream frozen manifest")
        job = completed.get("job_id")
        require(re.fullmatch(r"[0-9a-f]{16}", str(job or ""))
                and completed.get("attempt") == attempt
                and completed.get("paths", {}).get("REPO") == str(repo)
                and completed.get("paths", {}).get("VLM_SUBMISSION_RECEIPT") == str(native_path)
                and submitted.get("job_id") == job and submitted.get("status") == "submitted"
                and submitted.get("exit_code") == 0 and submitted.get("attempt") == native_attempt
                and submitted.get("launch_commit") == SMOKE1_FROZEN
                and submitted.get("manifest_sha256") == manifest_sha,
                "actual native upstream identity")
        if key == "smoke1_precheck":
            require(job == SMOKE1_JOB and completed.get("allocation_attempt") == native_attempt,
                    "actual Smoke1 a02 allocation")
        else:
            require(completed.get("checkout_commit") == SMOKE1_FROZEN,
                    "upstream evaluation source HEAD")
        require(completed.get("source_sha256") and completed.get("artifact_sha256"),
                "upstream source/artifact hashes missing")
        for name, expected in completed["source_sha256"].items():
            relative = Path(name)
            require(not relative.is_absolute() and ".." not in relative.parts,
                    "upstream source path")
            require(sha(repo / relative) == expected, "upstream source changed")
        for name, expected in completed["artifact_sha256"].items():
            require(Path(name).name == name, "upstream artifact path")
            require(sha(path.parent / name) == expected, "upstream artifact changed")
        jobs[key] = {"job_id": job, "completion_path": str(path),
                     "completion_sha256": sha(path), "submission_path": str(native_path),
                     "submission_sha256": sha(native_path)}
    return jobs


def exact_worker_gate(helper):
    # Run only the frozen prior_gate block. No identity wait, secret loading,
    # worker output, runtime/data staging, CUDA, model loading or training.
    tree = ast.parse(HELPER.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    phase_try = next(n for n in main.body if isinstance(n, ast.Try))
    artifact = next(n for n in main.body if isinstance(n, ast.FunctionDef) and n.name == "artifact")

    def phase(node, value):
        return (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "phase"
                and isinstance(node.value, ast.Constant) and node.value.value == value)

    begin = next(i for i, n in enumerate(phase_try.body) if phase(n, "prior_gate"))
    end = next(i for i, n in enumerate(phase_try.body) if phase(n, "local_preparation"))
    require(begin < end, "frozen gate boundaries")
    captured = {}

    def capture(path, value):
        require(Path(path) == ROOT / "worker/prelaunch-gate.json" and not captured,
                "unexpected gate output")
        captured.update(value)

    def forbidden(*_args, **_kwargs):
        raise RuntimeError("resume-first must not invoke any later-stage dependency")

    namespace = dict(vars(helper))
    namespace.update(repo=REPO, scratch=SCRATCH, setup=SETUP, root=EXPERIMENT_ROOT,
                     worker=ROOT / "worker", mode="resume-first", resume=0, loaded=0,
                     head=FROZEN, run_root=RUN_ROOT, out=OUTPUT, sources={},
                     read=read, sha=sha, write=capture, prior=forbidden, checkpoint=forbidden)
    block = ast.Module(body=[artifact, *phase_try.body[begin:end]], type_ignores=[])
    exec(compile(block, str(HELPER) + ":prior_gate", "exec"), namespace)
    require(captured.get("status") == "passed"
            and captured.get("prior_completion_sha256") == {}, "frozen first-stage gate")
    return captured


def retry_evidence():
    require(sha(RETRY_AUDIT) == RETRY_AUDIT_SHA, "reviewed retry audit changed")
    evidence = read(RETRY_AUDIT)
    require(evidence.get("schema") == "small-vlm-smoke4-retry-audit/v1"
            and evidence.get("status") == "passed"
            and evidence.get("approved_core") == CORE
            and evidence.get("launch_commit") == FROZEN
            and evidence.get("helper_sha256") == HELPER_SHA
            and evidence.get("storage_route") == "nas-to-node-local"
            and evidence.get("outside_allowed_paths") == [], "reviewed retry source identity")
    failed = evidence["prior_failed_completion"]
    require(sha(failed["path"]) == failed["sha256"], "original failed attempt changed")
    actual = read(failed["path"])
    require(actual.get("status") == "failed" and actual.get("exit_code") == 2
            and actual.get("job_id") == failed["job_id"], "original failed attempt identity")
    for name, expected in evidence["unchanged_source_sha256"].items():
        require(sha(REPO / name) == expected, "original training or staging source changed")
    for name, expected in evidence["manifest_sha256"].items():
        require(sha(SETUP / name) == expected, "a02 manifest changed")
    return {"path": str(RETRY_AUDIT), "sha256": RETRY_AUDIT_SHA}


def validate():
    unspent()
    frozen(REPO, FROZEN)
    require(not git(REPO, "diff", "--name-only", CORE, "HEAD", "--", ".", ":!experiments",
                    ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"),
            "PR43 approved core changed")
    require(sha(MANIFEST) == MANIFEST_SHA and sha(HELPER) == HELPER_SHA,
            "frozen exact four-GPU resume-first manifest/helper")
    require(sha(REPO / "uv.lock") == LOCK, "runtime lock")
    readme = REPO / "experiments" / EXPERIMENT / "README.md"
    sha(readme)
    text = readme.read_text()
    require(re.search(r"^commit: *" + RECORDED + r" *$", text, re.M)
            and re.search(r"^runner: *seed *$", text, re.M), "recorded PR43 approval/runner")
    retry = retry_evidence()
    gate = read(GATE)  # Existing root publication only; this controller never creates a gate.
    require(retry in gate.get("approval_sync", {}).get("evidence", []), "retry audit absent from root gate")
    jobs = upstream_evidence(gate)
    dataset = read(DATA)
    require(dataset.get("status") == "verified" and len(dataset.get("files", [])) == 2116,
            "actual complete NAS corpus receipt")
    os.environ.update(REPO=str(REPO), VLM_SCRATCH=str(SCRATCH), VLM_SMOKE4_MODE="resume-first",
                      VLM_RUNTIME_SHA256=RUNTIME, VLM_DATA_RECEIPT=str(DATA),
                      VLM_NAS_RECAP=str(DATA.parent),
                      VLM_RECAP_WDS="/tmp/small-vlm-seed-data/encoder-recap-clean-v1",
                      VLM_OP_TOKEN_FILE=str(SCRATCH / "private/runners-token"))
    spec = importlib.util.spec_from_file_location("frozen_smoke4", HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)  # Pinned stdlib definitions only; main() is not invoked.
    require(helper.CORE == CORE and helper.RUNTIME_CORE == RUNTIME_CORE
            and helper.RUNTIME_SHA == RUNTIME and helper.LOCK == LOCK
            and helper.EXPERIMENT == EXPERIMENT
            and helper.MODES["resume-first"] == ("resume-check", "resume-check", 0, 0, 4, 4, 2700),
            "frozen helper contract")
    checked = exact_worker_gate(helper)
    for path in list(observed):
        sha(path)
    frozen(REPO, FROZEN)
    unspent()
    return {"gate_path": str(GATE), "gate_sha256": sha(GATE), "actual_upstream": jobs,
            "data_receipt_sha256": sha(DATA), "frozen_helper_sha256": HELPER_SHA,
            "approval_sync": {"status": checked["approval_sync"]["status"],
                              "recorded_commit": checked["approval_sync"]["recorded_commit"],
                              "evidence": [{"path": e["path"], "sha256": e["sha256"]}
                                           for e in checked["approval_sync"]["evidence"]]}}


def create_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main():
    try:
        upstream = validate()
    except Exception as error:
        raise SystemExit("submission refused: missing/mismatched prerequisite ("
                         + type(error).__name__
                         + "); require the actual a02 setup results and published PR43 gate/approval evidence") from None
    ROOT.mkdir(parents=True, exist_ok=True)
    command = ["/usr/local/bin/mlx", "job", "submitv2", "--path", str(MANIFEST)]
    create_json(ROOT / "submission-attempt.json", {
        "attempt": ATTEMPT, "manifest_sha256": MANIFEST_SHA, "launch_commit": FROZEN,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": command, "upstream_gate": upstream})
    try:
        # Private create-only raw log preserves partial output even on timeout.
        with (ROOT / "submission.log").open("xb") as raw_log:
            process = subprocess.run(command, stdout=raw_log, stderr=subprocess.STDOUT, timeout=180)
            raw_log.flush()
            os.fsync(raw_log.fileno())
        raw = (ROOT / "submission.log").read_text(errors="replace")
        ids = list(dict.fromkeys(re.findall(r"/development/instance/jobs/([0-9a-f]{16})", raw)))
        receipt = {
            "attempt": ATTEMPT, "job_id": ids[0] if len(ids) == 1 else None, "job_ids": ids,
            "manifest_sha256": MANIFEST_SHA, "launch_commit": FROZEN, "exit_code": process.returncode,
            "status": "submitted" if process.returncode == 0 and len(ids) == 1 else "failed_or_ambiguous",
            "submitted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "upstream_gate": upstream}
        create_json(ROOT / "submission.json", receipt)
    except Exception as error:
        create_json(ROOT / "submission-error.json", {
            "error_class": type(error).__name__, "outcome": "unknown; inspect platform before retry"})
        raise SystemExit("submission outcome unknown; inspect platform before retry") from None
    print(json.dumps(receipt, sort_keys=True), flush=True)
    if receipt["status"] != "submitted":
        raise SystemExit("submission failed or ambiguous; inspect platform before retry")


if __name__ == "__main__":
    main()
