#!/usr/bin/env python3
"""Stdlib-only native receipts for the prescribed 100-image eval and API judge."""

import hashlib
import json
import math
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(8 << 20), b""):
            value.update(part)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def paths():
    repo = Path(os.environ["REPO"])
    return (
        repo,
        repo / "experiments/2026-10-14-seed-onboarding-smoke/setup",
        Path(os.environ["VLM_SMOKE_DIR"]),
    )


def write(name, value):
    with (paths()[2] / name).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def kind():
    value = os.environ["VLM_FULL_EVAL_KIND"]
    if value not in ("eval", "judge"):
        raise ValueError("invalid full kind")
    return value


def job_id():
    receipt = read(os.environ["VLM_SUBMISSION_RECEIPT"])
    job = str(receipt.get("job_id", ""))
    if (
        not re.fullmatch(r"[0-9a-f]{16}", job)
        or receipt.get("attempt") != os.environ["VLM_SMOKE_ATTEMPT"]
    ):
        raise ValueError("actual native submission id/attempt missing or mismatched")
    if receipt.get("manifest_sha256") != digest(paths()[1] / f"merlin-full-{kind()}.yaml"):
        raise ValueError("submitted manifest hash mismatch")
    if os.environ.get("VLM_MERLIN_JOB_ID", job) not in ("", job):
        raise ValueError("inherited native id mismatch")
    head = subprocess.run(
        ["git", "-C", str(paths()[0]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    ).stdout.strip()
    if receipt.get("launch_commit") != head:
        raise ValueError("submission receipt does not identify this frozen launch commit")
    return job


def prior(path, schema):
    result = read(path)
    if (
        result.get("schema") != schema
        or result.get("status") != "passed"
        or result.get("exit_code") != 0
        or result.get("scheduler") != "merlin/arnold"
        or not re.fullmatch(r"[0-9a-f]{16}", str(result.get("job_id", "")))
        or result.get("approved_commit") != os.environ["VLM_APPROVED_COMMIT"]
        or result.get("paths", {}).get("VLM_RUNTIME_SHA256") != os.environ["VLM_RUNTIME_SHA256"]
    ):
        raise ValueError("preceding completion did not pass with this core/runtime")
    return result


def checked_artifact(completion, parent, name):
    path = Path(parent) / name
    if completion.get("artifact_sha256", {}).get(name) != digest(path):
        raise ValueError("preceding artifact hash mismatch: " + name)
    return read(path)


def expected_captions():
    checklist = Path(os.environ["VLM_BENCHMARKS"]) / "CAPEval/data/checklist.jsonl"
    names = [
        json.loads(line)["img_path"] for line in checklist.read_text().splitlines() if line.strip()
    ][:100]
    if len(names) != 100 or len(set(names)) != 100:
        raise ValueError("CAPEval needs 100 distinct checklist images")
    return names


def gate():
    path = Path(os.environ["VLM_FULL_TRAIN_COMPLETION"])
    training = prior(path, "small-vlm-merlin-smoke1-train/v1")
    result = checked_artifact(training, path.parent, "training-result.json")
    submission_path = (
        Path(os.environ["VLM_SCRATCH"]) / "setup/smoke1-local-allocation-a02/submission.json"
    )
    submitted = read(submission_path)
    if (
        submitted.get("job_id") != training["job_id"]
        or submitted.get("attempt") != "smoke1-local-allocation-a02"
        or training.get("allocation_attempt") != submitted["attempt"]
        or training.get("paths", {}).get("VLM_SUBMISSION_RECEIPT") != str(submission_path)
        or not re.fullmatch(r"[0-9a-f]{40}", str(submitted.get("launch_commit", "")))
        or not re.fullmatch(r"[0-9a-f]{64}", str(submitted.get("manifest_sha256", "")))
    ):
        raise ValueError("training completion does not identify the actual a02 native submission")
    checkpoint = Path(os.environ["CHECKPOINT"])
    expected_training = {
        "launcher": "devtools/train_precision_control.slurm",
        "arguments": ["control", "fp32", "full"],
        "nproc": 4,
        "gradient_accumulation_steps": 2,
        "tokens_per_rank": 8000,
        "schedule_horizon": 22667,
        "stop_after_updates": 300,
    }
    state = read(checkpoint / "trainer_state.json")
    marker = read(checkpoint / "checkpoint_complete.json")
    if (
        training.get("attempt") != "smoke1-train-local-a02"
        or training.get("training") != expected_training
        or result.get("status") != "completed"
        or result.get("global_step") != 300
        or result.get("checkpoint") != str(checkpoint)
        or state.get("global_step") != 300
        or marker.get("global_step") != 300
        or marker.get("world_size") != 4
    ):
        raise ValueError("preceding result is not the expected four-rank checkpoint-300")
    for name in (
        "uv.lock",
        "devtools/train_precision_control.slurm",
        "devtools/train_precision_control.py",
        "devtools/clusters/merlin.sh",
    ):
        if training.get("source_sha256", {}).get(name) != digest(paths()[0] / name):
            raise ValueError("preceding training source hash mismatch")
    losses = [row["loss"] for row in state.get("log_history", []) if "loss" in row]
    if not losses or any(
        not isinstance(value, (int, float)) or not math.isfinite(value) for value in losses
    ):
        raise ValueError("training state lacks finite recorded losses")
    evidence = {
        "status": "passed",
        "training_job_id": training["job_id"],
        "training_completion_sha256": digest(path),
        "training_submission_sha256": digest(submission_path),
        "training_result_sha256": digest(path.parent / "training-result.json"),
        "checkpoint": str(checkpoint),
        "trainer_state_sha256": digest(checkpoint / "trainer_state.json"),
        "checkpoint_complete_sha256": digest(checkpoint / "checkpoint_complete.json"),
    }
    capeval = Path(os.environ["VLM_BENCHMARKS"]) / "CAPEval"
    capeval_commit = subprocess.run(
        ["git", "-C", str(capeval), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    ).stdout.strip()
    if capeval_commit != "4097b9c8f246609b426f14791caf9f74e7e44657":
        raise ValueError("CAPEval checkout is not the pinned runbook revision")
    evidence["capeval_commit"] = capeval_commit
    if kind() == "eval":
        manifest = read(Path(os.environ["VLM_COCO1000"]) / "manifest.json")
        samples = manifest["samples"]
        if len(samples) < 100 or len({row["key"] for row in samples[:100]}) != 100:
            raise ValueError("COCO manifest lacks 100 distinct samples")
        for row in samples[:100]:
            for sample in (row, samples[row["donor_index"]]):
                if not (Path(os.environ["VLM_COCO1000"]) / sample["image"]).is_file():
                    raise ValueError("missing original COCO image or shuffled donor")
        for name in expected_captions():
            if not (Path(os.environ["VLM_BENCHMARKS"]) / "CAPEval/data/image" / name).is_file():
                raise ValueError("missing CAPEval image")
    else:
        eval_path = Path(os.environ["VLM_FULL_EVAL_COMPLETION"])
        evaluation = prior(eval_path, "small-vlm-merlin-full-eval/v1")
        evaluated = checked_artifact(evaluation, eval_path.parent, "result.json")
        eval_submission_path = eval_path.parent.parent / "submission.json"
        eval_submitted = read(eval_submission_path)
        eval_manifest = "experiments/2026-10-14-seed-onboarding-smoke/setup/merlin-full-eval.yaml"
        if (
            evaluation.get("attempt") != "full-eval-a02"
            or eval_submitted.get("job_id") != evaluation["job_id"]
            or eval_submitted.get("attempt") != evaluation["attempt"]
            or eval_submitted.get("launch_commit") != evaluation.get("checkout_commit")
            or eval_submitted.get("manifest_sha256")
            != evaluation.get("source_sha256", {}).get(eval_manifest)
        ):
            raise ValueError(
                "evaluation completion does not identify the actual full-eval submission"
            )
        if (
            evaluated.get("status") != "passed"
            or evaluated.get("checkpoint") != str(checkpoint)
            or evaluated.get("output_dir") != os.environ["EVAL_OUTPUT"]
            or evaluated.get("limit") != 100
            or evaluated.get("kind") != "eval"
            or evaluated.get("coco_rows") != 100
            or evaluated.get("caption_count") != 100
        ):
            raise ValueError("preceding evaluation did not finish the same full protocol")
        predecessor = checked_artifact(evaluation, eval_path.parent, "prior-gate.json")
        if predecessor.get("training_completion_sha256") != digest(path):
            raise ValueError("evaluation was not gated on this actual 300-step completion")
        for name, expected in evaluated["output_sha256"].items():
            if (
                Path(name).name != name
                or digest(Path(os.environ["EVAL_OUTPUT"]) / name) != expected
            ):
                raise ValueError("evaluation output changed before judging")
        validate_eval(Path(os.environ["EVAL_OUTPUT"]))
        token = Path(os.environ["VLM_OP_TOKEN_FILE"])
        if (
            token.resolve().is_relative_to(paths()[0].resolve())
            or not token.is_file()
            or stat.S_IMODE(token.stat().st_mode) != 0o600
        ):
            raise ValueError("runner token must be outside checkout with mode 600")
        if any(
            os.environ.get(key)
            for key in (
                "OP_SERVICE_ACCOUNT_TOKEN",
                "AZURE_OPENAI_ENDPOINT",
                "AZURE_OPENAI_API_KEY",
                "AZURE_OPENAI_DEPLOYMENT",
                "AZURE_OPENAI_API_VERSION",
                "_VLM_SECRETS_LOADED",
                "VLM_ENV_FILE",
                "VLM_OP_ENV_FILE",
                "CAPARENA_JUDGE_MODEL",
            )
        ):
            raise ValueError("judge credentials must come only from the approved token-file loader")
        if not os.access(os.environ["VLM_OP"], os.X_OK):
            raise ValueError("public op executable is missing")
        evidence.update(
            eval_job_id=evaluation["job_id"],
            eval_completion_sha256=digest(eval_path),
            eval_submission_sha256=digest(eval_submission_path),
        )
    write("prior-gate.json", evidence)


def base():
    repo, setup, _ = paths()
    mode = kind()
    sources = [
        "uv.lock",
        "devtools/eval_precision_control.slurm",
        "devtools/eval_capeval_judge.slurm",
        "devtools/paper_heldout_score.py",
        "devtools/eval_capeval_caption.py",
        "devtools/eval_capeval_judge.py",
        "devtools/cluster_env.sh",
        "devtools/secrets.sh",
        "devtools/clusters/merlin.sh",
        "devtools/launcher_provenance.sh",
        "devtools/runner-secrets.env",
    ]
    sources += [
        str((setup / name).relative_to(repo))
        for name in (
            f"merlin-full-{mode}.yaml",
            "merlin_full_eval.sh",
            "full_eval_receipt.py",
            "gpu_compute_smoke.py",
        )
    ]
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    ).stdout.strip()
    return {
        "schema": f"small-vlm-merlin-full-{mode}/v1",
        "kind": mode,
        "scheduler": "merlin/arnold",
        "job_id": os.environ.get("VLM_JOB_ID") or None,
        "native_ids": {
            key: os.environ.get(key)
            for key in ("ARNOLD_ID", "ARNOLD_TRIAL_ID", "ARNOLD_WORKER_NUM")
        },
        "launcher_job_id_mapping": {
            "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
            "source": "actual Merlin submission id; legacy identity/provenance only",
            "scheduler_is_slurm": False,
        },
        "attempt": os.environ["VLM_SMOKE_ATTEMPT"],
        "host": socket.gethostname(),
        "approved_commit": os.environ["VLM_APPROVED_COMMIT"],
        "checkout_commit": head,
        "started_at_utc": os.environ["VLM_SMOKE_STARTED_AT"],
        "limit": 100,
        "checkpoint": os.environ["CHECKPOINT"],
        "max_new_tokens": 1024,
        "sdpa_backend": "math",
        "requested_resources": {"gpus": 1, "cpus": 1, "memory_mib": 30720}
        if mode == "eval"
        else {"gpus": 0, "cpus": 2, "memory_mib": 8192},
        "deadlines_seconds": {
            "runtime_staging": 900,
            "original_launcher_max": 5400 if mode == "eval" else 2700,
            "outer": 5400 if mode == "eval" else 2700,
            "receipt_reserve": 45,
            "staging_counts_toward_outer": True,
        },
        "paths": {
            key: os.environ.get(key)
            for key in (
                "REPO",
                "VLM_VENV",
                "VLM_RUNTIME_SHA256",
                "VLM_RUNTIME_ARCHIVE",
                "VLM_SUBMISSION_RECEIPT",
                "VLM_FULL_TRAIN_COMPLETION",
                "VLM_FULL_EVAL_COMPLETION",
                "OUTPUT_DIR",
                "CAPTIONS",
                "VLM_LOCAL_JOB_ROOT",
                "TORCH_EXTENSIONS_DIR",
                "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "XDG_CACHE_HOME",
                "CUDA_CACHE_PATH",
                "TMPDIR",
            )
        },
        "source_sha256": {name: digest(repo / name) for name in sources},
        "auto_retry": False,
        "scope": "Smoke 1 prescribed 100-image evaluation of checkpoint-300; numerical acceptance and collection remain separate.",
    }


def validate_eval(output):
    coco = read(output / "coco1000.json")
    captions = read(output / "capeval-captions.json")
    meta = read(output / "capeval-captions.metadata.json")
    provenance = read(output / "capeval-captions.provenance.json")
    expected = read(Path(os.environ["VLM_COCO1000"]) / "manifest.json")["samples"][:100]
    if (
        coco.get("checkpoint") != os.environ["CHECKPOINT"]
        or coco.get("sdpa_backend") != "math"
        or len(coco.get("rows", [])) != 100
        or [row.get("key") for row in coco["rows"]] != [row["key"] for row in expected]
        or coco.get("checkpoint_config_sha256")
        != digest(Path(os.environ["CHECKPOINT"]) / "config.json")
    ):
        raise ValueError("COCO result is not the expected checkpoint/100 math-SDPA scores")
    for row in coco["rows"]:
        if row.get("target_tokens", 0) <= 0 or any(
            not isinstance(row.get(name + "_nll_sum"), (int, float))
            or not math.isfinite(row[name + "_nll_sum"])
            for name in ("correct", "shuffled", "blank")
        ):
            raise ValueError("COCO row lacks finite scored tokens")
    if (
        not isinstance(captions, dict)
        or set(captions) != set(expected_captions())
        or any(not isinstance(value, str) or not value.strip() for value in captions.values())
        or meta.get("num_images") != 100
        or meta.get("checkpoint") != os.environ["CHECKPOINT"]
        or meta.get("decoding", {}).get("max_new_tokens") != 1024
        or meta.get("decoding", {}).get("do_sample") is not False
        or meta.get("disabled_reader_layers") != []
        or provenance.get("checkpoint") != os.environ["CHECKPOINT"]
        or provenance.get("settings") != {"max_new_tokens": 1024, "disabled_reader_layers": []}
    ):
        raise ValueError("CAPEval output is not 100 complete original greedy captions")
    if not (output / "checkpoint-sha256.txt").read_text().strip():
        raise ValueError("original checkpoint hash provenance missing")
    return {"coco_rows": 100, "caption_count": 100, "coco_aggregate": coco.get("aggregate")}


def validate_judge(output):
    def jsonl(name):
        return [
            json.loads(line) for line in (output / name).read_text().splitlines() if line.strip()
        ]

    prepared, rows = jsonl("prepared.jsonl"), jsonl("evaluate.jsonl")
    metadata = read(output / "judge_metadata.json")
    expected = {row["image_id"]: row for row in prepared}
    if (
        len(prepared) != 100
        or len(expected) != 100
        or len(rows) != 100
        or len({row.get("image_id") for row in rows}) != 100
        or {row.get("image_id") for row in rows} != set(expected)
        or metadata.get("num_images") != 100
        or metadata.get("captions") != os.environ["CAPTIONS"]
        or metadata.get("official_capeval_commit") != "4097b9c8f246609b426f14791caf9f74e7e44657"
    ):
        raise ValueError("judge output is missing 100 distinct expected images or provenance")
    for row in rows:
        unit = expected[row["image_id"]]
        count = len(unit["checklist_items"])
        verdicts = row.get("gt_verdicts", [])
        if (
            row.get("status") != "ok"
            or row.get("model_id") != os.environ["MODEL_NAME"]
            or row.get("caption") != unit["caption"]
            or row.get("total1") != count
            or len(verdicts) != count
            or sorted(v.get("item_index", -1) for v in verdicts) != list(range(count))
            or any(v.get("verdict") not in ("yes", "no", "not_mentioned") for v in verdicts)
        ):
            raise ValueError("judge contains an incomplete, duplicate or mismatched image result")
    total = sum(row["total1"] for row in rows)
    if total <= 0 or metadata.get("num_checklist_items") != total:
        raise ValueError("judge checklist total mismatch")
    return {
        "judged_images": 100,
        "checklist_items": total,
        "judge_metadata_file": "judge_metadata.json",
    }


def sanitize(line):
    line = re.sub(r"https?://[^\s\"'<>]+", "[REDACTED_URL]", line)
    line = re.sub(r"(?i)([\"']?authorization[\"']?\s*[=:]\s*)[^\r\n]+", r"\1[REDACTED]", line)
    return re.sub(
        r"(?i)([\"']?(?:api[-_]key|authorization|sig|AccountKey|SharedAccessSignature|AZURE_[A-Z_]+|OP_SERVICE_ACCOUNT_TOKEN)[\"']?\s*[=:]\s*)[\"']?[^\s,;}\"']+",
        r"\1[REDACTED]",
        line,
    )


def run():
    mode = kind()
    outer = 5400 if mode == "eval" else 2700
    remaining = int(float(os.environ["VLM_FULL_STARTED_EPOCH"]) + outer - time.time() - 45)
    if remaining <= 0:
        raise TimeoutError("original-launcher deadline exhausted")
    write("execution-budget.json", {"original_launcher_seconds": remaining, "outer_seconds": outer})
    command = [
        "timeout",
        "--signal=TERM",
        "--kill-after=30s",
        str(remaining) + "s",
        "bash",
        str(paths()[1] / "merlin_full_eval.sh"),
        mode,
        "--original",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )

    def stop():
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            except ProcessLookupError:
                pass

    def interrupted(signum, _frame):
        stop()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    suppressed = 0
    try:
        with (paths()[2] / "original.log").open("x") as log:
            for line in process.stdout:
                if mode == "judge" and not (
                    re.fullmatch(
                        r"\[evaluate\] model=[A-Za-z0-9_-]+ total=\d+ done=\d+ todo=\d+ items=\d+\s*",
                        line,
                    )
                    or re.fullmatch(r"\[\d+/\d+\] [A-Za-z0-9_./-]+ ok\s*", line)
                    or re.fullmatch(r"end=[0-9T:+.-]+\s*", line)
                    or line.strip() == "full-secret-load: failed"
                ):
                    # API exception strings may contain response bodies or credentials.
                    # Preserve allowlisted progress only; structured output is checked below.
                    suppressed += 1
                    continue
                safe = sanitize(line)
                log.write(safe)
                log.flush()
                print(safe, end="", flush=True)
            code = process.wait(timeout=40)
            note = (
                f"original-launcher-exit={code} suppressed_unstructured_judge_lines={suppressed}\n"
            )
            log.write(note)
            print(note, end="", flush=True)
        return code
    finally:
        stop()


def result():
    output = Path(os.environ["OUTPUT_DIR"])
    details = validate_eval(output) if kind() == "eval" else validate_judge(output)
    files = sorted(path for path in output.iterdir() if path.is_file())
    write(
        "result.json",
        {
            "status": "passed",
            "kind": kind(),
            "limit": 100,
            "checkpoint": os.environ["CHECKPOINT"],
            "output_dir": str(output),
            **details,
            "output_sha256": {path.name: digest(path) for path in files},
        },
    )


def receipt(code):
    worker = paths()[2]
    success = worker / "result.json"
    if code == 0 and (not success.is_file() or read(success).get("status") != "passed"):
        code = 3
    record = base()
    record.update(
        status="passed" if code == 0 else "failed",
        exit_code=code,
        ended_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        artifact_sha256={path.name: digest(path) for path in worker.iterdir() if path.is_file()},
    )
    write("completion.json", record)
    print("merlin-full-receipt: " + json.dumps(record, sort_keys=True), flush=True)
    return code


if __name__ == "__main__":
    try:
        mode = sys.argv[1]
        if mode == "job-id":
            print(job_id())
        elif mode == "start":
            write("start.json", base())
        elif mode == "gate":
            gate()
        elif mode == "run":
            sys.exit(run())
        elif mode == "result":
            result()
        elif mode == "receipt":
            sys.exit(receipt(int(sys.argv[2])))
        else:
            raise ValueError("unknown recorder mode")
    except Exception as error:
        print("full-recorder-error: " + type(error).__name__, file=sys.stderr, flush=True)
        sys.exit(2)
