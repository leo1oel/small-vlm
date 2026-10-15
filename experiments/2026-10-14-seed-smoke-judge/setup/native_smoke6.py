#!/usr/bin/env python3
"""Native Smoke 6 workers; validate_gate is read-only and submits nothing."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time

EXPERIMENT = "2026-10-14-seed-smoke-judge"
CORE = "b32c74ada2524b2a9137c7efd64d181832b4131f"
SMOKE1_CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
RUNTIME_SHA = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
LOCK = "47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560"
MODEL = "gpt-5.4-2026-03-05"
CAPEVAL = "4097b9c8f246609b426f14791caf9f74e7e44657"
# GPUs, CPUs, MiB, entire allocation seconds, caption limit, judge passes.
MODES = {"judge-check": (0, 2, 8192, 900, 5, 1),
         "fixed-captions": (0, 2, 8192, 5400, 100, 3),
         "scores": (1, 1, 30720, 5400, 100, 0),
         "captions": (1, 1, 30720, 5400, 100, 0),
         "judge": (0, 2, 8192, 14400, 100, 3),
         "summary": (0, 2, 8192, 1200, 100, 0)}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True,
                                   stderr=subprocess.DEVNULL, timeout=30).strip()


def paths(mode, repo=None, scratch=None):
    require(mode in MODES, "unknown mode")
    repo = Path(repo or os.environ["REPO"])
    scratch = Path(scratch or os.environ["VLM_SCRATCH"])
    root = scratch / "setup" / EXPERIMENT
    run = scratch / "runs" / (EXPERIMENT + "-a01")
    attempt = "smoke6-" + mode + "-a01"
    output = run / mode if mode in ("judge-check", "fixed-captions") else run / "tier-a"
    if mode == "judge": output /= "judge"
    return {"repo": repo, "scratch": scratch, "root": root, "run": run, "attempt": attempt,
            "worker": root / attempt / "worker", "output": output,
            "setup": repo / "experiments" / EXPERIMENT / "setup",
            "checkpoint": scratch / "runs/2026-10-14-seed-onboarding-smoke-a02/control/fp32/full/checkpoint-300"}


def artifact(completed, parent, name):
    require(completed.get("artifact_sha256", {}).get(name) == sha(parent / name), "artifact changed")
    return read(parent / name)


def check_ref_hash(ref, expected=None):
    path = Path(ref["path"])
    require(path.is_absolute() and (expected is None or path == expected)
            and sha(path) == ref["sha256"], "evidence path/hash mismatch")
    return path


def checked_ref(ref, expected=None):
    path = check_ref_hash(ref, expected)
    return path, read(path)


def hash_files(root, expected):
    require(bool(expected), "missing file hashes")
    for name, expected_hash in expected.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts,
                "file hash path escapes root")
        require(sha(root / relative) == expected_hash, "hashed file changed")


def smoke1_completion(ref, scratch, attempt, schema):
    path, value = checked_ref(ref, scratch / "setup" / attempt / "worker/completion.json")
    require(value.get("schema") == schema and value.get("status") == "passed"
            and value.get("exit_code") == 0 and value.get("scheduler") == "merlin/arnold"
            and value.get("attempt") == attempt and value.get("approved_commit") == SMOKE1_CORE
            and value.get("paths", {}).get("VLM_RUNTIME_SHA256") == RUNTIME_SHA
            and re.fullmatch(r"[0-9a-f]{16}", str(value.get("job_id", ""))), "Smoke1 completion did not pass")
    upstream_repo = Path(value["paths"]["REPO"])
    require(upstream_repo.parent == scratch.parent and upstream_repo.name.startswith("small-vlm-launch-"),
            "unexpected upstream launch checkout")
    hash_files(upstream_repo, value.get("source_sha256"))
    hash_files(path.parent, value.get("artifact_sha256"))
    native_attempt = value.get("allocation_attempt") or attempt
    submitted_path = scratch / "setup" / native_attempt / "submission.json"
    submitted = read(submitted_path)
    require(value["paths"].get("VLM_SUBMISSION_RECEIPT") == str(submitted_path)
            and submitted.get("attempt") == native_attempt and submitted.get("status") == "submitted"
            and submitted.get("exit_code") == 0 and submitted.get("job_id") == value["job_id"],
            "Smoke1 native submission mismatch")
    if value.get("checkout_commit"):
        require(value["checkout_commit"] == git(upstream_repo, "rev-parse", "HEAD")
                == submitted.get("launch_commit"), "Smoke1 evaluation source HEAD mismatch")
    return path, value


def own_prior(p, mode, head, require_pass=True):
    previous = paths(mode, p["repo"], p["scratch"])
    path = previous["worker"] / "completion.json"
    completed = read(path); submitted = read(path.parent.parent / "submission.json")
    require(completed.get("schema") == "small-vlm-merlin-smoke6/v1"
            and completed.get("scheduler") == "merlin/arnold"
            and completed.get("mode") == mode and completed.get("attempt") == previous["attempt"]
            and completed.get("approved_commit") == CORE and completed.get("launch_commit") == head
            and completed.get("runtime_sha256") == RUNTIME_SHA
            and re.fullmatch(r"[0-9a-f]{16}", str(completed.get("job_id", "")))
            and submitted.get("status") == "submitted" and submitted.get("exit_code") == 0
            and submitted.get("job_id") == completed["job_id"]
            and submitted.get("attempt") == previous["attempt"] and submitted.get("launch_commit") == head
            and submitted.get("manifest_sha256") == sha(p["setup"] / f"merlin-smoke6-{mode}.yaml"),
            "predecessor native/source identity mismatch")
    hash_files(p["repo"], completed.get("source_sha256"))
    hash_files(path.parent, completed.get("artifact_sha256"))
    require(completed.get("status") in ("passed", "failed", "accepted_missing_recap"),
            "predecessor has not terminated")
    if require_pass:
        require(completed["status"] == "passed" and completed.get("exit_code") == 0,
                "predecessor did not pass")
    result = None
    if "result.json" in completed["artifact_sha256"]:
        result = artifact(completed, path.parent, "result.json")
        hash_files(previous["output"], result["output_sha256"])
    if require_pass:
        require(result is not None and result.get("status") == "passed", "predecessor result missing")
    return {"path": str(path), "sha256": sha(path), "job_id": completed["job_id"],
            "status": completed["status"], "result": result}


def validate_gate(mode, repo=None, scratch=None):
    """Read-only pre-submission gate. Missing evidence raises immediately; no waits."""
    p = paths(mode, repo, scratch); repo = p["repo"]; scratch = p["scratch"]
    head = git(repo, "rev-parse", "HEAD")
    require(not git(repo, "status", "--porcelain", "--untracked-files=all"), "launch checkout is not clean")
    require(not git(repo, "diff", "--name-only", CORE, "HEAD", "--", ".", ":!experiments",
                    ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"), "approved core changed")
    require(sha(repo / "uv.lock") == LOCK, "runtime lock mismatch")
    require(not any(x.exists() for x in (p["root"] / "STOP", p["worker"].parent / "STOP", scratch / "setup/STOP")),
            "STOP requested")
    gate_path = p["root"] / "prelaunch-gate.json"; gate = read(gate_path)
    expected = {"schema": "small-vlm-merlin-smoke6-prelaunch/v1", "status": "passed", "approved_commit": CORE,
                "launch_commit": head, "runtime_sha256": RUNTIME_SHA, "output_root": str(p["run"])}
    require(all(gate.get(k) == v for k, v in expected.items()), "root gate absent or mismatched")
    recorded = re.search(r"^commit: *([0-9a-f]{40}) *$", (repo / "experiments" / EXPERIMENT / "README.md").read_text(), re.M)
    approval = gate["approval_sync"]
    require(recorded and approval.get("status") == "passed" and approval.get("recorded_commit") == recorded[1]
            and approval.get("evidence"), "approval sync evidence missing")
    for ref in approval["evidence"]: check_ref_hash(ref)
    setup_path, setup_gate = checked_ref(gate["smoke1_setup_gate"], scratch / "setup/smoke1-train-local-a02/prelaunch-gate.json")
    require(setup_gate.get("schema") == "small-vlm-merlin-smoke1-prelaunch/v1"
            and setup_gate.get("status") == "passed" and setup_gate.get("approved_commit") == SMOKE1_CORE
            and setup_gate.get("runtime_sha256") == RUNTIME_SHA, "Smoke1 setup gate did not pass")
    upstream = {}
    for key, attempt, schema in (
        ("precheck", "train-precheck-local-a02", "small-vlm-merlin-train-precheck/v1"),
        ("four_image_eval", "four-image-eval-a02", "small-vlm-merlin-four-image-eval/v1"),
        ("four_image_judge", "four-image-judge-a02", "small-vlm-merlin-four-image-judge/v1")):
        path, completed = smoke1_completion(gate["smoke1_" + key], scratch, attempt, schema)
        result = artifact(completed, path.parent, "training-result.json" if key == "precheck" else "result.json")
        if key == "precheck":
            checkpoint4 = scratch / "runs/2026-10-14-seed-onboarding-smoke-smoke-a02/control/fp32/smoke/checkpoint-4"
            require(result.get("global_step") == 4 and result.get("status") == "completed"
                    and result.get("checkpoint") == str(checkpoint4)
                    and completed.get("training") == {"launcher": "devtools/train_precision_control.slurm",
                        "arguments": ["control", "fp32", "smoke"], "nproc": 4,
                        "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
                        "schedule_horizon": 22667, "stop_after_updates": 4}
                    and read(checkpoint4 / "trainer_state.json").get("global_step") == 4
                    and read(checkpoint4 / "checkpoint_complete.json") == {"global_step": 4, "world_size": 4}
                    and setup_gate.get("train_completion_sha256") == sha(path), "Smoke1 four-step result mismatch")
        else:
            require(completed.get("limit") == 4 and result.get("limit") == 4 and result.get("status") == "passed",
                    "Smoke1 four-image result mismatch")
            hash_files(Path(result["output_dir"]), result.get("output_sha256"))
            check = setup_gate.get("checks", {}).get(key, {})
            require(check.get("status") == "passed" and check.get("launch_id") == completed["job_id"],
                    "Smoke1 setup gate does not bind native result")
            refs = {str(check_ref_hash(ref)): ref["sha256"] for ref in check.get("evidence", [])}
            require(refs.get(str(path)) == sha(path) and refs.get(str(path.parent / "result.json")) == sha(path.parent / "result.json"),
                    "Smoke1 setup evidence missing")
        upstream[key] = {"path": str(path), "sha256": sha(path), "job_id": completed["job_id"]}
    benchmark = scratch / "benchmarks/CAPEval"
    require(git(benchmark, "rev-parse", "HEAD") == CAPEVAL, "CAPEval revision mismatch")
    fixed = repo / "experiments" / EXPERIMENT / "results/tillicum-default-levers/capeval-captions.json"
    require(len(read(fixed)) == 100, "fixed caption set must have 100 images")
    baseline = None
    if mode not in ("judge-check", "fixed-captions"):
        train_path, train = smoke1_completion(gate["smoke1_training"], scratch, "smoke1-train-local-a02", "small-vlm-merlin-smoke1-train/v1")
        trained = artifact(train, train_path.parent, "training-result.json")
        checkpoint = p["checkpoint"]
        require(trained.get("status") == "completed" and trained.get("global_step") == 300
                and train.get("training") == {"launcher": "devtools/train_precision_control.slurm",
                    "arguments": ["control", "fp32", "full"], "nproc": 4,
                    "gradient_accumulation_steps": 2, "tokens_per_rank": 8000,
                    "schedule_horizon": 22667, "stop_after_updates": 300}
                and trained.get("checkpoint") == str(checkpoint)
                and read(checkpoint / "trainer_state.json").get("global_step") == 300
                and read(checkpoint / "checkpoint_complete.json") == {"global_step": 300, "world_size": 4},
                "actual completed Smoke1 checkpoint-300 missing")
        eval_path, evaluated = smoke1_completion(gate["smoke1_baseline"], scratch, "full-eval-a02", "small-vlm-merlin-full-eval/v1")
        result = artifact(evaluated, eval_path.parent, "result.json")
        prior = artifact(evaluated, eval_path.parent, "prior-gate.json")
        baseline_root = scratch / "runs/2026-10-14-seed-onboarding-smoke-a02/eval/control"
        require(result.get("status") == "passed" and result.get("limit") == 100
                and result.get("checkpoint") == str(checkpoint) and result.get("output_dir") == str(baseline_root)
                and result.get("coco_rows") == 100 and prior.get("training_completion_sha256") == sha(train_path),
                "actual Smoke1 first-100 baseline missing")
        hash_files(baseline_root, result["output_sha256"])
        coco = read(baseline_root / "coco1000.json")
        validate_coco(coco, checkpoint, scratch)
        baseline = {"path": str(baseline_root / "coco1000.json"), "sha256": sha(baseline_root / "coco1000.json"),
                    "caption_token_nll_correct": coco["aggregate"]["caption_token_weighted_nll"][0],
                    "training_completion_sha256": sha(train_path), "eval_completion_sha256": sha(eval_path)}
    dependencies = [] if mode == "judge-check" else ["judge-check"]
    if mode == "judge": dependencies += ["captions"]
    if mode == "summary": dependencies += ["scores", "captions", "judge"]
    prior = {name: own_prior(p, name, head, require_pass=(mode != "summary" or name == "judge-check"))
             for name in dependencies}
    return {"status": "passed", "gate_sha256": sha(gate_path), "launch_commit": head,
            "smoke1_setup_sha256": sha(setup_path), "upstream": upstream, "baseline": baseline,
            "dependencies": prior, "fixed_captions_sha256": sha(fixed)}


def validate_coco(value, checkpoint, scratch):
    manifest = scratch / "benchmarks/paper-heldout-20261002-coco-val1000/manifest.json"
    expected = read(manifest)["samples"][:100]
    require(value.get("checkpoint") == str(checkpoint) and value.get("sdpa_backend") == "math"
            and value.get("checkpoint_config_sha256") == sha(checkpoint / "config.json")
            and value.get("manifest_sha256") == sha(manifest)
            and len(value.get("rows", [])) == 100
            and [r.get("key") for r in value["rows"]] == [r["key"] for r in expected], "COCO protocol mismatch")
    hash_files(checkpoint, value.get("weight_files_sha256"))
    nll = value["aggregate"]["caption_token_weighted_nll"]
    require(value["aggregate"].get("n_pairs") == 100 and value["aggregate"].get("conditions") == ["correct", "shuffled", "blank"]
            and len(nll) == 3 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in nll),
            "COCO first-100 caption-token aggregates missing")


def judge_result(output, captions, limit, passes, name):
    summary = []
    for number in range(1, passes + 1):
        directory = output / f"pass-{number}"
        prepared = [json.loads(x) for x in (directory / "prepared.jsonl").read_text().splitlines() if x.strip()][:limit]
        rows = [json.loads(x) for x in (directory / "evaluate.jsonl").read_text().splitlines() if x.strip()]
        expected = {row["image_id"]: row for row in prepared}; meta = read(directory / "judge_metadata.json")
        require(len(prepared) == len(expected) == len(rows) == limit
                and len({r.get("image_id") for r in rows}) == limit
                and {r.get("image_id") for r in rows} == set(expected), "judge image coverage mismatch")
        for row in rows:
            unit = expected[row["image_id"]]; count = len(unit["checklist_items"])
            verdicts = row.get("gt_verdicts", [])
            require(row.get("status") == "ok" and row.get("model_id") == name and row.get("caption") == unit["caption"]
                    and row.get("total1") == count and len(verdicts) == count
                    and sorted(v.get("item_index", -1) for v in verdicts) == list(range(count))
                    and all(v.get("verdict") in ("yes", "no", "not_mentioned") for v in verdicts), "judge item coverage mismatch")
        items = sum(r["total1"] for r in rows)
        require(items > 0 and (limit != 100 or items == 5169) and meta.get("num_images") == limit
                and meta.get("num_checklist_items") == items and meta.get("captions") == str(captions)
                and meta.get("official_capeval_commit") == CAPEVAL and meta.get("response_models") == [MODEL],
                "judge model/count provenance mismatch")
        metric = read(directory / "metrics.json")["models"][name]["summary"]
        require(all(isinstance(metric.get(k), (int, float)) and math.isfinite(metric[k]) for k in ("C", "P")),
                "judge metrics missing")
        require((directory / "verdicts.jsonl").is_file(), "compact verdicts missing")
        summary.append({"pass": number, "images": limit, "items": items, "C": metric["C"], "P": metric["P"], "response_models": meta["response_models"]})
    return {"passes": summary, "C_spread": max(x["C"] for x in summary) - min(x["C"] for x in summary)}


def outputs(mode, p):
    out = p["output"]
    if mode in ("judge-check", "fixed-captions", "judge"):
        return [f for f in out.rglob("*") if f.is_file()]
    names = {"scores": ["coco1000.json", "recap256.jsonl", "recap256.header.json", "timings-scores.tsv"],
             "captions": ["capeval-captions.json", "capeval-captions.metadata.json", "capeval-captions.provenance.json",
                          "capeval-caption-stats.json", "timings-captions.tsv"], "summary": ["tier_a.json"]}[mode]
    return [out / name for name in names if (out / name).is_file()]


def validate_result(mode, p, gate, child_code):
    out = p["output"]; details = {}; status = "passed"
    if mode in ("judge-check", "fixed-captions", "judge"):
        require(child_code == 0, "original judge failed")
        details = judge_result(out, Path(os.environ["CAPTIONS"]), MODES[mode][4], MODES[mode][5], os.environ["MODEL_NAME"])
    elif mode == "scores":
        coco = read(out / "coco1000.json"); validate_coco(coco, p["checkpoint"], p["scratch"])
        baseline = read(gate["baseline"]["path"])
        require(sha(gate["baseline"]["path"]) == gate["baseline"]["sha256"], "Smoke1 baseline changed")
        delta = abs(coco["aggregate"]["caption_token_weighted_nll"][0] - baseline["aggregate"]["caption_token_weighted_nll"][0])
        require(delta <= 0.01, "COCO caption-token NLL differs from Smoke1 by more than 0.01")
        details["coco_caption_token_nll_delta"] = delta
        recap_manifest = p["scratch"] / "benchmarks/evalset-recap256/manifest.json"
        if not recap_manifest.is_file() and child_code != 0 and not (out / "recap256.jsonl").exists():
            status = "accepted_missing_recap"; details["recap256"] = "missing; permitted by approved spec"
        else:
            require(child_code == 0, "original scores failed")
            rows = [json.loads(x) for x in (out / "recap256.jsonl").read_text().splitlines() if x.strip()]
            require(len(rows) == 100 and [r["key"] for r in rows] == [s["key"] for s in read(recap_manifest)["samples"][:100]],
                    "ReCap first-100 coverage mismatch")
            require(all(r.get("target_tokens", 0) > 0 and all(isinstance(r.get(k), (int, float)) and math.isfinite(r[k])
                    for k in ("image", "text_only", "gray", "shuffled")) for r in rows), "ReCap finite scores missing")
            details["recap256_rows"] = 100
        require((out / "timings-scores.tsv").is_file(), "scores timings missing")
    elif mode == "captions":
        require(child_code == 0, "original captions failed")
        captions = read(out / "capeval-captions.json"); meta = read(out / "capeval-captions.metadata.json")
        checklist = p["scratch"] / "benchmarks/CAPEval/data/checklist.jsonl"
        expected = [json.loads(x)["img_path"] for x in checklist.read_text().splitlines() if x.strip()][:100]
        require(len(captions) == 100 and set(captions) == set(expected)
                and all(isinstance(x, str) and x.strip() for x in captions.values())
                and meta.get("num_images") == 100 and meta.get("checkpoint") == str(p["checkpoint"])
                and meta.get("decoding", {}).get("max_new_tokens") == 2048
                and meta.get("decoding", {}).get("do_sample") is False, "tier-A caption protocol mismatch")
        require((out / "capeval-caption-stats.json").is_file() and (out / "timings-captions.tsv").is_file(), "caption statistics/timings missing")
        details = {"caption_count": 100, "max_new_tokens": 2048, "sdpa_backend": "math"}
    else:
        require(child_code == 0, "original summary failed")
        value = read(out / "tier_a.json")
        require(all(gate["dependencies"][key]["status"] == "passed" for key in ("captions", "judge")), "tier-A predecessor failed")
        missing = gate["dependencies"]["scores"]["status"] == "accepted_missing_recap"
        require(gate["dependencies"]["scores"]["status"] in ("passed", "accepted_missing_recap"), "tier-A scores failed")
        require(set(value.get("measurements", [])) == ({"coco1000", "capeval"} if missing else {"coco1000", "recap256", "capeval"})
                and value.get("coco1000", {}).get("n_images") == 100
                and value.get("capeval", {}).get("n_images") == 100 and value["capeval"].get("n_passes") == 3
                and value["capeval"].get("captions"), "tier-A summary incomplete")
        require(all(value["capeval"].get(k, {}).get("ci95_two_level") for k in ("C", "P")), "tier-A intervals missing")
        require(value["coco1000"].get("caption_token", {}).get("nll_correct_ci95"), "COCO interval missing")
        if not missing:
            require(value.get("recap256", {}).get("n_images") == 100
                    and value["recap256"].get("nll_image", {}).get("ci95"), "ReCap interval missing")
        details = {"measurements": value["measurements"], "recap256_missing": missing}
    return {"status": status, "mode": mode, "output_dir": str(out), **details,
            "output_sha256": {str(f.relative_to(out)): sha(f) for f in outputs(mode, p)}}


def sanitize(line):
    line = re.sub(r"https?://[^\s\"'<>]+", "[REDACTED_URL]", line)
    return re.sub(r"(?i)([\"']?(?:api[-_]key|authorization|sig|AccountKey|SharedAccessSignature|AZURE_[A-Z_]+|OP_SERVICE_ACCOUNT_TOKEN)[\"']?\s*[=:]\s*)[^\r\n]+", r"\1[REDACTED]", line)


def main():
    mode = os.environ["VLM_SMOKE6_MODE"]; p = paths(mode); worker = p["worker"]
    resources = MODES[mode]; started = float(os.environ["VLM_ALLOCATION_STARTED_EPOCH"])
    deadline = started + resources[3]; job = None; head = None; sources = {}; active = None
    phase = "identity"; code = 1; child_code = None; status = "failed"; error_class = None
    worker.mkdir(parents=True, exist_ok=False)

    def remaining():
        require(not any(x.exists() for x in (p["root"] / "STOP", worker.parent / "STOP", p["scratch"] / "setup/STOP")), "STOP requested")
        seconds = int(deadline - time.time() - 45)
        if seconds <= 0: raise TimeoutError("allocation deadline")
        return seconds

    def terminate():
        if active is not None and active.poll() is None:
            try:
                os.killpg(active.pid, signal.SIGTERM); active.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL); active.wait()
            except ProcessLookupError:
                pass

    def run(command, name, cap=None, env=None):
        nonlocal active
        seconds = min(remaining(), cap or resources[3]); end = time.monotonic() + seconds
        active = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", bufsize=1, start_new_session=True, env=env)
        lines = queue.Queue()
        def reader():
            for line in active.stdout: lines.put(line)
            lines.put(None)
        threading.Thread(target=reader, daemon=True).start()
        try:
            with (worker / name).open("x") as log:
                ended = False
                while not ended:
                    remaining()
                    if time.monotonic() >= end: raise TimeoutError("child deadline")
                    try: line = lines.get(timeout=0.2)
                    except queue.Empty: continue
                    if line is None: ended = True
                    else:
                        clean = sanitize(line); log.write(clean); log.flush(); print(clean, end="", flush=True)
                return active.wait(timeout=max(1, int(end - time.monotonic())))
        finally:
            terminate(); active = None

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    try:
        receipt_path = worker.parent / "submission.json"
        # Only actual submission identity propagation may wait, for at most 30 seconds.
        until = time.monotonic() + 30
        while not receipt_path.is_file() and time.monotonic() < until:
            remaining(); time.sleep(1)
        submitted = read(receipt_path); job = submitted.get("job_id")
        head = git(p["repo"], "rev-parse", "HEAD")
        require(re.fullmatch(r"[0-9a-f]{16}", str(job or "")) and submitted.get("status") == "submitted"
                and submitted.get("exit_code") == 0 and submitted.get("attempt") == p["attempt"]
                and submitted.get("launch_commit") == head
                and submitted.get("manifest_sha256") == sha(p["setup"] / f"merlin-smoke6-{mode}.yaml"), "native submission identity mismatch")
        os.environ.update(VLM_JOB_ID=job, VLM_SMOKE_ATTEMPT=p["attempt"], VLM_SMOKE_DIR=str(worker), SLURM_JOB_ID=job)
        phase = "gate"; gate = validate_gate(mode)
        if mode in ("judge-check", "fixed-captions", "judge"):
            require(not p["output"].exists(), "judge output exists; preserve old attempt")
        else:
            require(not outputs(mode, p), "mode output exists; preserve old attempt")
        source_names = ["uv.lock", "devtools/clusters/merlin.sh", "devtools/cluster_env.sh", "devtools/secrets.sh",
                        "devtools/runner-secrets.env", "devtools/eval_tier_a.slurm", "devtools/eval_capeval_judge.slurm",
                        "devtools/eval_capeval_judge.py", "devtools/eval_capeval_caption.py", "devtools/paper_heldout_score.py",
                        "devtools/paper_heldout_eval.py", "devtools/read_shock_score.py", "devtools/eval_stats.py"]
        sources = {name: sha(p["repo"] / name) for name in source_names}
        sources.update({str(f.relative_to(p["repo"])): sha(f) for f in p["setup"].iterdir() if f.is_file()})
        write(worker / "prior-gate.json", gate)
        write(worker / "start.json", {"job_id": job, "attempt": p["attempt"], "mode": mode, "launch_commit": head,
              "source_sha256": sources, "started_epoch": started, "deadline_epoch": deadline,
              "resources": {"nodes": 1, "gpus": resources[0], "cpus": resources[1], "memory_mib": resources[2]}})
        local = Path("/tmp/small-vlm-seed-jobs") / job / p["attempt"]
        for key, name in (("TORCH_EXTENSIONS_DIR", "torch"), ("TRITON_CACHE_DIR", "triton"),
                          ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "cuda"),
                          ("XDG_CACHE_HOME", "cache"), ("TMPDIR", "tmp"), ("MSC_CACHE_DIR", "msc")):
            target = local / name; target.mkdir(parents=True, exist_ok=True); os.environ[key] = str(target)
        os.environ.update(TMP=os.environ["TMPDIR"], TEMP=os.environ["TMPDIR"])
        phase = "runtime"
        # Shared node runtime: serialize preparation, counting lock wait and copy inside the original wall limit.
        stage_end = time.monotonic() + min(900, remaining())
        with Path("/tmp/small-vlm-seed-runtime-data.lock").open("a") as lock:
            while True:
                try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    remaining()
                    if time.monotonic() >= stage_end: raise TimeoutError("runtime staging lock")
                    time.sleep(1)
            stage_env = {**os.environ, "VLM_APPROVED_COMMIT": SMOKE1_CORE}
            require(run(["/usr/bin/python3", str(p["setup"] / "runtime_stage.py"), "stage"], "runtime-stage.log",
                        max(1, int(stage_end - time.monotonic())), stage_env) == 0, "runtime stage failed")
        phase = "execute"
        fixed = p["repo"] / "experiments" / EXPERIMENT / "results/tillicum-default-levers/capeval-captions.json"
        captions = p["run"] / "tier-a/capeval-captions.json" if mode == "judge" else fixed
        model_name = EXPERIMENT + ("-smoke" if mode == "judge-check" else "-tier-a" if mode == "judge" else "-fixed-captions")
        os.environ.update(CHECKPOINT=str(p["checkpoint"]), OUTPUT_DIR=str(p["output"]), CAPTIONS=str(captions),
                          MODEL_NAME=model_name, LIMIT=str(resources[4]), PASSES=str(resources[5]),
                          MAX_NEW_TOKENS="2048", WORKERS="8", SLURM_CPUS_PER_TASK=str(resources[1]))
        if not resources[0]: os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if mode in ("judge-check", "fixed-captions", "judge"):
            token = Path(os.environ["VLM_OP_TOKEN_FILE"])
            require(token.is_file() and stat.S_IMODE(token.stat().st_mode) == 0o600
                    and not token.resolve().is_relative_to(p["repo"].resolve()), "external private runner token required")
            require(not any(os.environ.get(k) for k in ("OP_SERVICE_ACCOUNT_TOKEN", "AZURE_OPENAI_API_KEY", "_VLM_SECRETS_LOADED", "VLM_ENV_FILE", "VLM_OP_ENV_FILE")), "unexpected secret loader override")
        child_code = run(["bash", str(p["setup"] / "merlin_smoke6.sh"), "--original"], "original.log")
        phase = "result"; result = validate_result(mode, p, gate, child_code)
        write(worker / "result.json", result); status = result["status"]
        code = 0 if status == "passed" else (128 - child_code if child_code < 0 else child_code)
        require(git(p["repo"], "rev-parse", "HEAD") == head and not git(p["repo"], "status", "--porcelain", "--untracked-files=all"), "launch checkout changed")
        hash_files(p["repo"], sources)
    except BaseException as error:
        terminate(); error_class = type(error).__name__; status = "failed"
        code = int(error.code) if isinstance(error, SystemExit) and isinstance(error.code, int) else (child_code if child_code not in (None, 0) else 1)
        if code < 0: code = 128 - code
        print("smoke6 failed phase=" + phase + " error_class=" + error_class, flush=True)
    finally:
        terminate()
        record = {"schema": "small-vlm-merlin-smoke6/v1", "scheduler": "merlin/arnold", "job_id": job,
                  "native_ids": {k: os.environ.get(k) for k in ("ARNOLD_ID", "ARNOLD_TRIAL_ID", "ARNOLD_WORKER_NUM")},
                  "attempt": p["attempt"], "mode": mode, "approved_commit": CORE, "launch_commit": head,
                  "runtime_sha256": RUNTIME_SHA, "source_sha256": sources, "status": status, "exit_code": code,
                  "child_exit_code": child_code, "phase": phase, "error_class": error_class,
                  "output_dir": str(p["output"]), "started_epoch": started, "ended_epoch": time.time(),
                  "wall_limit_seconds": resources[3], "staging_counts_toward_wall_limit": True,
                  "launcher_job_id_mapping": {"SLURM_JOB_ID": job, "scheduler_is_slurm": False},
                  "artifact_sha256": {f.name: sha(f) for f in worker.iterdir() if f.is_file()}, "auto_retry": False}
        write(worker / "completion.json", record)
        print("smoke6-completion: " + json.dumps(record, sort_keys=True), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
