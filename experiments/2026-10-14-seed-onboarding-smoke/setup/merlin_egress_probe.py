#!/usr/bin/env python3
"""Original reachability check plus four bounded, discarded Azure blob ranges."""

import ast
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def paths():
    repo = Path(os.environ["REPO"])
    return (
        repo,
        repo / "experiments/2026-10-14-seed-onboarding-smoke/setup",
        Path(os.environ["VLM_EGRESS_DIR"]),
    )


def actual_job_id():
    _, setup, _ = paths()
    receipt = json.loads(Path(os.environ["VLM_SUBMISSION_RECEIPT"]).read_text())
    job = str(receipt.get("job_id", ""))
    if not re.fullmatch("[0-9a-f]{16}", job):
        raise ValueError("invalid job id")
    if receipt.get("attempt") != os.environ["VLM_EGRESS_ATTEMPT"]:
        raise ValueError("attempt mismatch")
    if receipt.get("manifest_sha256") != sha(setup / "merlin-egress.yaml"):
        raise ValueError("manifest mismatch")
    if os.environ.get("VLM_MERLIN_JOB_ID", job) != job:
        raise ValueError("inherited job identity mismatch")
    return job


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a signed query to another URL.
        raise HTTPError("redacted", code, "redirect refused", {}, None)


def canonical_blob(repo):
    wanted = {"CONTAINER", "CHECKPOINTS_PREFIX", "ARM_E"}
    constants = {}
    for node in ast.parse((repo / "devtools/fetch_azure_assets.py").read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    constants[target.id] = ast.literal_eval(node.value)
    return constants["CONTAINER"], constants["CHECKPOINTS_PREFIX"] + "/" + constants[
        "ARM_E"
    ] + "/model.safetensors"


def bandwidth(repo):
    container, blob = canonical_blob(repo)
    # Match fetch_azure_assets.py: SAS is a full account URL plus its query.
    parsed = urlsplit(os.environ.get("AZURE_SAS_TOKEN", "").strip().strip("\"'"))
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or not parsed.query
        or parsed.username
        or parsed.fragment
    ):
        raise ValueError("invalid signed account URL")
    signed_url = urlunsplit(
        (
            "https",
            parsed.netloc,
            parsed.path.rstrip("/") + "/" + container + "/" + quote(blob, safe="/"),
            parsed.query,
            "",
        )
    )
    size = 64 * 1024 * 1024
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.monotonic()
    deadline = started + 220  # <=20s socket timeout leaves a <=240s probe bound.

    def one(index):
        begin, end = index * size, (index + 1) * size - 1
        result = {
            "index": index,
            "start": begin,
            "end": end,
            "requested_bytes": size,
            "received_bytes": 0,
            "status": "failed",
        }
        tick = time.monotonic()
        try:
            request = Request(
                signed_url,
                headers={
                    "Range": f"bytes={begin}-{end}",
                    "Accept-Encoding": "identity",
                    "Cache-Control": "no-cache",
                },
            )
            with build_opener(NoRedirect()).open(request, timeout=20) as response:
                result["http_status"] = response.status
                content_range = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                )
                if (
                    response.status != 206
                    or not content_range
                    or tuple(map(int, content_range.groups()[:2])) != (begin, end)
                ):
                    raise ValueError("invalid partial response")
                result["blob_bytes"] = int(content_range.group(3))
                while result["received_bytes"] < size:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("probe deadline")
                    # read1 performs at most one underlying read, so a slowly
                    # trickling peer cannot indefinitely hide the shared deadline.
                    chunk = response.read1(min(1024 * 1024, size - result["received_bytes"]))
                    if not chunk:
                        break
                    result["received_bytes"] += len(chunk)
                if result["received_bytes"] != size:
                    raise ValueError("short partial response")
                result["status"] = "completed"
        except Exception as error:
            # URL, query, headers, response bodies and exception text are never emitted.
            result["error_type"] = type(error).__name__
            if isinstance(error, HTTPError):
                result["http_status"] = error.code
        result["elapsed_seconds"] = time.monotonic() - tick
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, range(4)))
    elapsed = time.monotonic() - started
    received = sum(item["received_bytes"] for item in results)
    return {
        "job_id": os.environ["VLM_JOB_ID"],
        "host": socket.gethostname(),
        "started_at_utc": started_utc,
        "ended_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "container": container,
        "canonical_blob": blob,
        "parallel_ranges": 4,
        "requested_bytes": size * 4,
        "received_bytes": received,
        "elapsed_seconds": elapsed,
        "aggregate_gbit_per_second": received * 8 / elapsed / 1e9,
        "all_ranges_completed": all(item["status"] == "completed" for item in results),
        "ranges": results,
        "bytes_retained": 0,
        "scope": "One host, four HTTPS ranges of the canonical ARM-E blob; includes TLS setup. Not a training-loader, sustained 4-GPU-node, or full-checkpoint integrity result.",
    }


def checks():
    repo, _, output = paths()
    original_start = time.monotonic()
    try:
        original = subprocess.run(
            ["bash", str(repo / "devtools/check_egress.slurm")],
            capture_output=True,
            text=True,
            timeout=300,
        )
        # Preserve only the original's contract summary lines, never unfiltered
        # curl/op error output or endpoint values from the captured pipe.
        summaries = [
            line
            for line in original.stdout.splitlines()
            if re.fullmatch(
                r"(?:wandb|azure-blob|azure-openai)-egress: (?:reachable|unreachable|skipped \(no [A-Z_]+\))",
                line,
            )
        ]
        reachable = {"exit_code": original.returncode, "summary_lines": summaries}
    except subprocess.TimeoutExpired:
        reachable = {"exit_code": 124, "summary_lines": [], "error_type": "TimeoutExpired"}
    reachable["elapsed_seconds"] = time.monotonic() - original_start
    save(output / "reachability.json", reachable)
    print("original-egress: " + json.dumps(reachable, sort_keys=True), flush=True)
    measured = bandwidth(repo)
    save(output / "bandwidth.json", measured)
    print("azure-range-bandwidth: " + json.dumps(measured, sort_keys=True), flush=True)
    return (
        0
        if reachable["exit_code"] == 0
        and len(reachable["summary_lines"]) == 3
        and measured["all_ranges_completed"]
        else 1
    )


def completion(code):
    repo, setup, output = paths()
    sources = [
        repo / "devtools/check_egress.slurm",
        repo / "devtools/fetch_azure_assets.py",
        repo / "devtools/cluster_env.sh",
        repo / "devtools/secrets.sh",
        repo / "devtools/clusters/merlin.sh",
    ]
    sources += [
        setup / name
        for name in ("merlin-egress.yaml", "merlin_egress.sh", "merlin_egress_probe.py")
    ]
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    record = {
        "scheduler": "merlin/arnold",
        "job_id": os.environ.get("VLM_JOB_ID") or None,
        "attempt": os.environ["VLM_EGRESS_ATTEMPT"],
        "host": socket.gethostname(),
        "runner": "seed",
        "cluster": "merlin",
        "exit_code": code,
        "approved_commit": os.environ["VLM_APPROVED_COMMIT"],
        "checkout_commit": commit,
        "status": "completed" if code == 0 else "failed",
        "started_at_utc": os.environ["VLM_EGRESS_STARTED_AT"],
        "ended_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_sha256": {str(p.relative_to(repo)): sha(p) for p in sources},
        "artifact_sha256": {p.name: sha(p) for p in output.iterdir() if p.is_file()},
        "note": "Completion means probes ran successfully, not that every endpoint was reachable or the training loader passed.",
    }
    save(output / "completion.json", record)
    print("merlin-egress-receipt: " + json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        mode = sys.argv[1]
        if mode == "job-id":
            print(actual_job_id())
        elif mode == "checks":
            sys.exit(checks())
        elif mode == "receipt":
            completion(int(sys.argv[2]))
        else:
            raise ValueError("unknown mode")
    except Exception as error:
        print("egress-probe-error: " + type(error).__name__, file=sys.stderr, flush=True)
        sys.exit(2)
