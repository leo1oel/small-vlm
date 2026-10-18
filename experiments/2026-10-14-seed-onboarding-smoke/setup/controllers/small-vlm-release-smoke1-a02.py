#!/usr/bin/env python3
"""Explicit a02 release only: validate all actual evidence before create-only publication."""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

os.umask(0o077)
sys.dont_write_bytecode = True
CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
RECORDED = "1453f6177b06bf697fd069a79de1601b376ca907"
FROZEN = "1bc1637e464ea0a835fafa54a9d5ed2c86790cf8"
JOB = "4d8253a5de242374"
RUNTIME = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
PINS = {
    "merlin_smoke1_train.sh": "f50b7384d39491d7852724b57ffe63cb6f79e18be22d7ce663bc335eec179815",
    "four_image_receipt.py": "c8a4a76ff8b28933f9c7d708ec6ca7f6a6781206a3e38e11c6bfd8a779f7ad24",
    "merlin-smoke1-local-allocation.yaml": "c19965e3a1427ca5c84f0c9e1ca43d43d570913bb3c9a7b58b8fda757f4f9e8f",
    "merlin-four-image-eval.yaml": "9541d31b045335ef06fe7c8efdf3b094b4846568ca1ce9a7aa96d6adb28ae2f2",
    "merlin-four-image-judge.yaml": "2cf886706e6ef493be4e7be12de3a0b80a670a1044fec6073821d49770edabb1",
}
BASE = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai")
SCRATCH = BASE / "small-vlm-seed"
PREFIX = "experiments/2026-10-14-seed-onboarding-smoke/setup"
ALLOCATION = BASE / "small-vlm-launch-smoke1-local-allocation-a02"
TRAIN_REPO = BASE / "small-vlm-launch-smoke1-train-local-a02"
ALLOCATION_ROOT = SCRATCH / "setup/smoke1-local-allocation-a02"
GATE = SCRATCH / "setup/smoke1-train-local-a02/prelaunch-gate.json"
CONTINUE = ALLOCATION_ROOT / "continue.json"
AUDIT = ALLOCATION_ROOT / "approval-sync-audit.json"
TRAIN = SCRATCH / "setup/train-precheck-local-a02/worker/completion.json"
EVAL = SCRATCH / "setup/four-image-eval-a02/worker/completion.json"
JUDGE = SCRATCH / "setup/four-image-judge-a02/worker/completion.json"
DATA = SCRATCH / "datasets/encoder-recap-clean-v1/download-completion.json"
LOCAL_DATA = "/tmp/small-vlm-seed-data/encoder-recap-clean-v1"
CHECKPOINT = (
    SCRATCH / "runs/2026-10-14-seed-onboarding-smoke-smoke-a02/control/fp32/smoke/checkpoint-4"
)
EVAL_OUTPUT = SCRATCH / "runs/2026-10-14-seed-onboarding-smoke-smoke-a02/eval"
observed = {}


def require(value, label):
    if not value:
        raise ValueError(label)


def digest(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    value = h.hexdigest()
    if path in observed:
        require(observed[path] == value, "evidence changed while checking")
    observed[path] = value
    return value


def read(path):
    digest(path)
    return json.loads(Path(path).read_text())


def ev(path):
    return {"path": str(path), "sha256": digest(path)}


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL, timeout=30
    ).strip()


def frozen_checkout(repo):
    require(git(repo, "rev-parse", "HEAD") == FROZEN, "unexpected frozen HEAD")
    require(not git(repo, "status", "--porcelain", "--untracked-files=all"), "checkout not clean")
    require(
        not git(
            repo,
            "diff",
            "--name-only",
            CORE,
            "HEAD",
            "--",
            ".",
            ":!experiments",
            ":!devtools/clusters/merlin.sh",
            ":!docs/clusters/merlin.md",
        ),
        "scientific core changed",
    )


def submission(path, attempt, manifest):
    value = read(path)
    require(
        value.get("status") == "submitted"
        and value.get("exit_code") == 0
        and value.get("attempt") == attempt
        and value.get("launch_commit") == FROZEN
        and value.get("manifest_sha256") == PINS[manifest]
        and re.fullmatch(r"[0-9a-f]{16}", str(value.get("job_id", ""))),
        "native submission identity",
    )
    return value


def completion(path, schema, attempt, job):
    value = read(path)
    require(
        value.get("schema") == schema
        and value.get("status") == "passed"
        and value.get("exit_code") == 0
        and value.get("attempt") == attempt
        and value.get("job_id") == job
        and value.get("scheduler") == "merlin/arnold"
        and value.get("approved_commit") == CORE
        and value.get("paths", {}).get("VLM_RUNTIME_SHA256") == RUNTIME,
        "upstream completion identity",
    )
    require(
        value.get("source_sha256") and value.get("artifact_sha256"),
        "missing source/artifact hashes",
    )
    for name, expected in value["source_sha256"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "source path")
        require(digest(TRAIN_REPO / relative) == expected, "upstream source hash")
    for name, expected in value["artifact_sha256"].items():
        require(Path(name).name == name, "artifact path")
        require(digest(path.parent / name) == expected, "upstream artifact hash")
    return value


def validate_approval(expected_hash):
    require(re.fullmatch(r"[0-9a-f]{64}", expected_hash), "approval SHA must be explicit")
    require(digest(AUDIT) == expected_hash, "approval audit SHA mismatch")
    audit = read(AUDIT)
    require(
        audit.get("schema") == "small-vlm-approval-audit/v1"
        and audit.get("status") == "passed"
        and audit.get("pr") == 40
        and audit.get("approved_core") == CORE
        and audit.get("recorded_commit") == RECORDED
        and audit.get("frozen_launch_commit") == FROZEN,
        "approval audit identities",
    )
    gh = audit.get("github", {})
    comment = gh.get("captain_approval_comment", {})
    require(
        "exp:approved" in gh.get("labels", [])
        and comment.get("id") == 6175572829
        and CORE in comment.get("body", "")
        and comment.get("author") == "leo1oel"
        and comment.get("url")
        == "https://github.com/leo1oel/small-vlm/pull/40#issuecomment-6175572829",
        "actual captain approval evidence",
    )
    require(
        audit.get("frozen_readme") == {"commit": RECORDED, "runner": "seed"},
        "frozen README approval identity",
    )
    require(
        audit.get("allowed_path_diffs") == {"core_to_recorded": [], "core_to_frozen": []},
        "allowed-path audit",
    )
    sync = audit.get("sync", {})
    command = sync.get("command", [])
    require(
        isinstance(command, list)
        and "sync" in command
        and "--no-linear" in command
        and "--no-wandb" in command
        and sync.get("exit_code") == 0
        and isinstance(sync.get("stdout"), str),
        "actual sync evidence",
    )
    spec = TRAIN_REPO / "experiments/2026-10-14-seed-onboarding-smoke/README.md"
    text = spec.read_text()
    digest(spec)
    require(
        re.search(r"^commit: *" + RECORDED + r" *$", text, re.M)
        and re.search(r"^runner: *seed *$", text, re.M),
        "frozen spec recorded head/runner",
    )
    require(
        not git(
            TRAIN_REPO,
            "diff",
            "--name-only",
            CORE,
            RECORDED,
            "--",
            ".",
            ":!experiments",
            ":!devtools/clusters/merlin.sh",
            ":!docs/clusters/merlin.md",
        ),
        "recorded core changed",
    )
    return {"status": "passed", "recorded_commit": RECORDED, "evidence": [ev(AUDIT)]}


def validate_full_gate_in_memory(candidate, payload):
    wrapper = TRAIN_REPO / PREFIX / "merlin_smoke1_train.sh"
    require(digest(wrapper) == PINS["merlin_smoke1_train.sh"], "frozen full wrapper SHA")
    pieces = re.findall(r"<<'PY'\n(.*?)\nPY(?:\n|$)", wrapper.read_text(), re.S)
    require(bool(pieces), "frozen CPU recorder missing")
    tree = ast.parse(pieces[0], filename=str(wrapper))
    # Keep the original imports/functions and exact gate branch. The only substitutions
    # are the not-yet-published gate JSON/hash and the recorder's output writer.
    definitions = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
    ]
    branch = next(node for node in tree.body if isinstance(node, ast.If))
    while not (
        isinstance(branch.test, ast.Compare)
        and isinstance(branch.test.left, ast.Name)
        and branch.test.left.id == "mode"
        and isinstance(branch.test.comparators[0], ast.Constant)
        and branch.test.comparators[0].value == "gate"
    ):
        require(
            len(branch.orelse) == 1 and isinstance(branch.orelse[0], ast.If),
            "frozen gate branch not found",
        )
        branch = branch.orelse[0]

    class VirtualGate(ast.NodeTransformer):
        count = 0

        def visit_Assign(self, node):
            if (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "gate"
            ):
                require(
                    ast.unparse(node.value) == "json.loads(gate_path.read_text())",
                    "unexpected frozen gate read",
                )
                self.count += 1
                return ast.copy_location(
                    ast.Assign(
                        targets=node.targets, value=ast.Name(id="candidate_gate", ctx=ast.Load())
                    ),
                    node,
                )
            return self.generic_visit(node)

    transformer = VirtualGate()
    gate_tree = transformer.visit(ast.Module(body=branch.body, type_ignores=[]))
    require(transformer.count == 1, "virtual gate input replacement count")
    namespace = {
        "repo": TRAIN_REPO,
        "setup": TRAIN_REPO / PREFIX,
        "worker": GATE.parent / "worker",
        "candidate_gate": candidate,
    }
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(wrapper), "exec"), namespace)
    captured = {}

    def capture(name, value):
        require(name == "prelaunch-gate.json", "unexpected worker gate output")
        captured.update(value)

    namespace["write"] = capture
    namespace["digest"] = lambda path: (
        hashlib.sha256(payload).hexdigest() if Path(path) == GATE else digest(path)
    )
    exec(compile(ast.fix_missing_locations(gate_tree), str(wrapper) + ":gate", "exec"), namespace)
    require(
        captured.get("status") == "passed"
        and captured.get("train_job_id") == JOB
        and captured.get("reviewed_gate_sha256") == hashlib.sha256(payload).hexdigest(),
        "exact full-worker gate did not pass",
    )


def prepare(expected_approval_hash):
    require(not GATE.exists() and not CONTINUE.exists(), "release already exists")
    require(not (GATE.parent / "worker").exists(), "full training attempt already exists")
    require(
        not (SCRATCH / "runs/2026-10-14-seed-onboarding-smoke-a02").exists(),
        "full output already exists",
    )
    require(not (ALLOCATION_ROOT / "worker/completion.json").exists(), "allocation already ended")
    frozen_checkout(ALLOCATION)
    frozen_checkout(TRAIN_REPO)
    for name, expected in PINS.items():
        require(digest(TRAIN_REPO / PREFIX / name) == expected, "frozen setup file changed")
    native = submission(
        ALLOCATION_ROOT / "submission.json",
        "smoke1-local-allocation-a02",
        "merlin-smoke1-local-allocation.yaml",
    )
    require(native["job_id"] == JOB, "a02 allocation ID")
    ready = read(ALLOCATION_ROOT / "worker/precheck-ready.json")
    require(
        ready.get("status") == "ready_for_external_eval"
        and ready.get("job_id") == JOB
        and ready.get("completion_path") == str(TRAIN)
        and ready.get("completion_sha256") == digest(TRAIN),
        "allocation did not publish this precheck",
    )
    training = completion(
        TRAIN, "small-vlm-merlin-train-precheck/v1", "train-precheck-local-a02", JOB
    )
    require(
        training.get("allocation_attempt") == "smoke1-local-allocation-a02"
        and training.get("paths", {}).get("VLM_SUBMISSION_RECEIPT")
        == str(ALLOCATION_ROOT / "submission.json"),
        "precheck allocation linkage",
    )
    require(
        read(CHECKPOINT / "trainer_state.json").get("global_step") == 4, "checkpoint is not step4"
    )
    evaluation_submission = submission(
        EVAL.parent.parent / "submission.json", "four-image-eval-a02", "merlin-four-image-eval.yaml"
    )
    judge_submission = submission(
        JUDGE.parent.parent / "submission.json",
        "four-image-judge-a02",
        "merlin-four-image-judge.yaml",
    )
    evaluation = completion(
        EVAL,
        "small-vlm-merlin-four-image-eval/v1",
        "four-image-eval-a02",
        evaluation_submission["job_id"],
    )
    judge = completion(
        JUDGE,
        "small-vlm-merlin-four-image-judge/v1",
        "four-image-judge-a02",
        judge_submission["job_id"],
    )
    require(
        evaluation.get("checkout_commit") == FROZEN and judge.get("checkout_commit") == FROZEN,
        "evaluation frozen HEAD",
    )
    os.environ.update(
        REPO=str(TRAIN_REPO),
        VLM_APPROVED_COMMIT=CORE,
        VLM_RUNTIME_SHA256=RUNTIME,
        VLM_TRAIN_PRECHECK_COMPLETION=str(TRAIN),
        VLM_FOUR_IMAGE_EVAL_COMPLETION=str(EVAL),
        VLM_FOUR_IMAGE_JUDGE_COMPLETION=str(JUDGE),
        VLM_PRELAUNCH_GATE=str(GATE),
        VLM_NAS_RECAP=str(DATA.parent),
        VLM_DATA_RECEIPT=str(DATA),
        VLM_RECAP_WDS=LOCAL_DATA,
        VLM_RUNS_ROOT=str(SCRATCH / "runs"),
        VLM_SMOKE_DIR=str(GATE.parent / "worker"),
        CHECKPOINT=str(CHECKPOINT),
        VLM_BENCHMARKS=str(SCRATCH / "benchmarks"),
        VLM_COCO1000=str(SCRATCH / "benchmarks/paper-heldout-20261002-coco-val1000"),
        CAPTIONS=str(EVAL_OUTPUT / "capeval-captions.json"),
        MODEL_NAME="2026-10-14-seed-onboarding-smoke-smoke-a02",
    )
    # Stdlib validators read results only; do not invoke gate(), secret loaders, models or GPUs.
    helper_path = TRAIN_REPO / PREFIX / "four_image_receipt.py"
    spec = importlib.util.spec_from_file_location("frozen_results", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.validate_eval(EVAL_OUTPUT)
    helper.validate_judge(EVAL_OUTPUT / "judge")
    data = read(DATA)
    require(
        data.get("status") == "verified" and len(data.get("files", [])) == 2116,
        "full NAS dataset receipt",
    )
    checks = {
        "data_choice": {
            "status": "passed",
            "launch_id": JOB,
            "route": "nas-to-node-local",
            "source": str(DATA.parent),
            "destination": LOCAL_DATA,
            "download_completion_sha256": digest(DATA),
            "evidence": [
                ev(TRAIN),
                ev(TRAIN.parent / "training-result.json"),
                ev(TRAIN.parent / "data-stage.json"),
                ev(TRAIN.parent / "data-files.json"),
                ev(DATA),
            ],
        },
        "four_image_eval": {
            "status": "passed",
            "launch_id": evaluation["job_id"],
            "limit": 4,
            "checkpoint": str(CHECKPOINT),
            "evidence": [
                ev(EVAL),
                ev(EVAL.parent / "result.json"),
                ev(EVAL.parent / "prior-gate.json"),
            ],
        },
        "four_image_judge": {
            "status": "passed",
            "launch_id": judge["job_id"],
            "limit": 4,
            "checkpoint": str(CHECKPOINT),
            "evidence": [
                ev(JUDGE),
                ev(JUDGE.parent / "result.json"),
                ev(JUDGE.parent / "prior-gate.json"),
            ],
        },
        "approval_sync": validate_approval(expected_approval_hash),
    }
    candidate = {
        "schema": "small-vlm-merlin-smoke1-prelaunch/v1",
        "status": "passed",
        "approved_commit": CORE,
        "runtime_sha256": RUNTIME,
        "train_completion_sha256": digest(TRAIN),
        "checks": checks,
    }
    payload = encoded(candidate)
    validate_full_gate_in_memory(candidate, payload)
    continuation = {
        "schema": "small-vlm-merlin-smoke1-continuation/v1",
        "status": "approved",
        "job_id": JOB,
        "approved_commit": CORE,
        "runtime_sha256": RUNTIME,
        "train_precheck_completion_sha256": digest(TRAIN),
        "prelaunch_gate_sha256": hashlib.sha256(payload).hexdigest(),
        "training_checkout": str(TRAIN_REPO),
        "training_commit": FROZEN,
        "training_wrapper_sha256": PINS["merlin_smoke1_train.sh"],
    }
    for path in list(observed):
        digest(path)
    require(
        not (ALLOCATION_ROOT / "worker/completion.json").exists(),
        "allocation ended during validation",
    )
    return payload, encoded(continuation)


def publish(gate_bytes, continue_bytes):
    # Stage complete, fsynced files first; hard links publish atomically without replacement.
    pending = []
    try:
        for final, payload in ((GATE, gate_bytes), (CONTINUE, continue_bytes)):
            final.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix="." + final.name + ".pending-", dir=final.parent)
            pending.append((Path(name), final))
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
        require(not GATE.exists() and not CONTINUE.exists(), "release appeared during validation")
        os.link(pending[0][0], GATE)
        try:
            os.link(
                pending[1][0], CONTINUE
            )  # The worker sees only a complete final directive, published last.
        except BaseException:
            # No directive was published by this process. Remove only our exact inode if still unreferenced.
            if not CONTINUE.exists() and GATE.stat().st_ino == pending[0][0].stat().st_ino:
                GATE.unlink()
            raise
        for directory in {GATE.parent, CONTINUE.parent}:
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--approval-sha256", required=True, help="SHA256 of the actual live approval-sync-audit.json"
)
args = parser.parse_args()
try:
    gate_bytes, continue_bytes = prepare(args.approval_sha256)
    publish(gate_bytes, continue_bytes)
except Exception as error:
    raise SystemExit(
        "release refused or publication incomplete: "
        + type(error).__name__
        + "; inspect evidence and the two paths before any manual retry"
    ) from None
print(
    json.dumps(
        {
            "job_id": JOB,
            "status": "continuation_published",
            "prelaunch_gate": str(GATE),
            "prelaunch_gate_sha256": hashlib.sha256(gate_bytes).hexdigest(),
            "continue": str(CONTINUE),
            "continue_sha256": hashlib.sha256(continue_bytes).hexdigest(),
        },
        sort_keys=True,
    )
)
