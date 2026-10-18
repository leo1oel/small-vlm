#!/usr/bin/env python3
"""One explicit native submission; refuse immediately unless actual upstream gates pass."""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.umask(0o077)
sys.dont_write_bytecode = True
KIND = "judge"
ATTEMPT = "four-image-judge-a02"
FROZEN_MANIFEST_SHA = "2cf886706e6ef493be4e7be12de3a0b80a670a1044fec6073821d49770edabb1"
FROZEN_HELPER_SHA = "c8a4a76ff8b28933f9c7d708ec6ca7f6a6781206a3e38e11c6bfd8a779f7ad24"
ALLOCATION_MANIFEST_SHA = "c19965e3a1427ca5c84f0c9e1ca43d43d570913bb3c9a7b58b8fda757f4f9e8f"
EVAL_MANIFEST_SHA = "9541d31b045335ef06fe7c8efdf3b094b4846568ca1ce9a7aa96d6adb28ae2f2"
CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
RUNTIME = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
FROZEN_SOURCE_COMMIT = "1bc1637e464ea0a835fafa54a9d5ed2c86790cf8"
TRAINING_JOB_ID = "4d8253a5de242374"
BASE = Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai")
SCRATCH = BASE / "small-vlm-seed"
PREFIX = "experiments/2026-10-14-seed-onboarding-smoke/setup"
launch_repo = BASE / ("small-vlm-launch-" + ATTEMPT)
manifest = launch_repo / PREFIX / ("merlin-four-image-" + KIND + ".yaml")
out = SCRATCH / "setup" / ATTEMPT
precheck_path = SCRATCH / "setup/train-precheck-local-a02/worker/completion.json"
eval_path = SCRATCH / "setup/four-image-eval-a02/worker/completion.json"
smoke_root = SCRATCH / "runs/2026-10-14-seed-onboarding-smoke-smoke-a02"
checkpoint = smoke_root / "control/fp32/smoke/checkpoint-4"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            value.update(data)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def submission(path, attempt, expected_sha):
    value = read(path)
    require(
        value.get("status") == "submitted"
        and value.get("exit_code") == 0
        and value.get("attempt") == attempt
        and value.get("manifest_sha256") == expected_sha
        and re.fullmatch(r"[0-9a-f]{16}", str(value.get("job_id", ""))),
        "upstream native submission",
    )
    return value


def evidence(value, path, expected_attempt, job):
    require(
        value.get("attempt") == expected_attempt and value.get("job_id") == job,
        "upstream native identity",
    )
    require(
        bool(value.get("source_sha256")) and bool(value.get("artifact_sha256")),
        "missing upstream hashes",
    )
    for name, expected in value["source_sha256"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "source path")
        require(digest(launch_repo / relative) == expected, "upstream source hash")
    for name, expected in value["artifact_sha256"].items():
        require(Path(name).name == name, "artifact path")
        require(digest(path.parent / name) == expected, "upstream artifact hash")


def gate():
    require(digest(manifest) == FROZEN_MANIFEST_SHA, "frozen manifest hash")
    helper_path = launch_repo / PREFIX / "four_image_receipt.py"
    require(digest(helper_path) == FROZEN_HELPER_SHA, "frozen worker gate hash")
    launch_commit = subprocess.check_output(
        ["git", "-C", str(launch_repo), "rev-parse", "HEAD"], text=True, timeout=20
    ).strip()
    require(launch_commit == FROZEN_SOURCE_COMMIT, "frozen checkout HEAD")
    require(
        not subprocess.check_output(
            ["git", "-C", str(launch_repo), "status", "--porcelain", "--untracked-files=all"],
            text=True,
            timeout=20,
        ).strip(),
        "launch checkout is not clean",
    )
    allocation = submission(
        SCRATCH / "setup/smoke1-local-allocation-a02/submission.json",
        "smoke1-local-allocation-a02",
        ALLOCATION_MANIFEST_SHA,
    )
    require(allocation["job_id"] == TRAINING_JOB_ID, "expected a02 native allocation")
    os.environ.update(
        REPO=str(launch_repo),
        VLM_FOUR_IMAGE_KIND=KIND,
        VLM_APPROVED_COMMIT=CORE,
        VLM_RUNTIME_SHA256=RUNTIME,
        VLM_TRAIN_PRECHECK_COMPLETION=str(precheck_path),
        VLM_FOUR_IMAGE_EVAL_COMPLETION=str(eval_path),
        CHECKPOINT=str(checkpoint),
        EVAL_OUTPUT=str(smoke_root / "eval"),
        VLM_SMOKE_DIR=str(out / "worker"),
        VLM_BENCHMARKS=str(SCRATCH / "benchmarks"),
        VLM_COCO1000=str(SCRATCH / "benchmarks/paper-heldout-20261002-coco-val1000"),
        VLM_OP_TOKEN_FILE=str(SCRATCH / "private/runners-token"),
        VLM_OP=str(SCRATCH / "runtime/op-2.41.0"),
    )
    spec = importlib.util.spec_from_file_location("frozen_four_image_gate", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)  # Frozen stdlib-only gate; no models or credential loading.
    training = helper.prior(precheck_path, "small-vlm-merlin-train-precheck/v1")
    evidence(training, precheck_path, "train-precheck-local-a02", TRAINING_JOB_ID)
    require(
        training.get("training")
        == {
            "launcher": "devtools/train_precision_control.slurm",
            "arguments": ["control", "fp32", "smoke"],
            "nproc": 4,
            "gradient_accumulation_steps": 2,
            "tokens_per_rank": 8000,
            "schedule_horizon": 22667,
            "stop_after_updates": 4,
        },
        "exact four-step training shape",
    )
    if KIND == "judge":
        submitted = submission(
            SCRATCH / "setup/four-image-eval-a02/submission.json",
            "four-image-eval-a02",
            EVAL_MANIFEST_SHA,
        )
        evaluation = helper.prior(eval_path, "small-vlm-merlin-four-image-eval/v1")
        evidence(evaluation, eval_path, "four-image-eval-a02", submitted["job_id"])
        preceding = helper.checked_artifact(evaluation, eval_path.parent, "prior-gate.json")
        require(
            preceding.get("status") == "passed"
            and preceding.get("training_job_id") == TRAINING_JOB_ID
            and preceding.get("training_completion_sha256") == digest(precheck_path)
            and preceding.get("checkpoint") == str(checkpoint),
            "eval precheck linkage",
        )
    captured = {}

    def capture(name, value):
        require(name == "prior-gate.json", "unexpected worker gate output")
        captured.update(value)

    helper.write = (
        capture  # Reuse exact worker checks without creating its future output directory.
    )
    helper.gate()
    require(captured.get("status") == "passed", "worker gate did not pass")
    captured.update(
        frozen_gate_source_commit=FROZEN_SOURCE_COMMIT, gate_helper_sha256=FROZEN_HELPER_SHA
    )
    return launch_commit, captured


try:
    launch_commit, upstream_gate = gate()
except Exception as error:
    raise SystemExit(
        "submission refused: upstream/frozen-checkout gate failed ("
        + type(error).__name__
        + "); inspect actual evidence; no waiting or submission"
    ) from None
out.mkdir(parents=True, exist_ok=True)
if (
    (out / "submission.json").exists()
    or (out / "submission.log").exists()
    or (out / "worker").exists()
):
    raise SystemExit(
        "submission refused: existing attempt output; inspect platform before any retry"
    )
command = ["/usr/local/bin/mlx", "job", "submitv2", "--path", str(manifest)]
with (out / "submission-attempt.json").open("x") as f:
    json.dump(
        {
            "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "manifest_sha256": FROZEN_MANIFEST_SHA,
            "launch_commit": launch_commit,
            "command": command,
            "upstream_gate": upstream_gate,
        },
        f,
        indent=2,
    )
    f.flush()
    os.fsync(f.fileno())
try:
    r = subprocess.run(command, capture_output=True, text=True, timeout=180)
except Exception as error:
    with (out / "submission-error.json").open("x") as f:
        json.dump(
            {
                "error_class": type(error).__name__,
                "outcome": "unknown; inspect platform before retry",
            },
            f,
        )
    raise SystemExit("submission outcome unknown; inspect platform before retry") from None
raw = r.stdout + "\n" + r.stderr
with (out / "submission.log").open("x") as f:
    f.write(raw)
ids = list(dict.fromkeys(re.findall(r"/development/instance/jobs/([0-9a-f]{16})", raw)))
result = {
    "attempt": ATTEMPT,
    "job_id": ids[0] if len(ids) == 1 else None,
    "job_ids": ids,
    "manifest_sha256": FROZEN_MANIFEST_SHA,
    "launch_commit": launch_commit,
    "exit_code": r.returncode,
    "status": "submitted" if r.returncode == 0 and len(ids) == 1 else "failed_or_ambiguous",
    "submitted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "upstream_gate": upstream_gate,
}
with (out / "submission.json").open("x") as f:
    json.dump(result, f, indent=2)
    f.flush()
    os.fsync(f.fileno())
print(json.dumps(result), flush=True)
if result["status"] != "submitted":
    raise SystemExit(2)
