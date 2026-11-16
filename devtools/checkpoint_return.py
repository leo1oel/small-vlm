"""Return a run's checkpoints through Azure, so later analysis does not need the runner's cluster.

A runner uploads the checkpoints an experiment needs after its jobs finish, and the
captain fetches them on Tillicum (docs/onboarding-external-agent.md, step 12):

  upload <id> <run> <run dir>   on the runner's cluster, from a node with outbound bandwidth
  fetch <id> [--run <run>] [--step <n>]   on Tillicum, from the spec's committed record

`upload` takes the newest complete checkpoint of the run directory (the one with
checkpoint_complete.json, else the highest step) plus every step in the spec's
`return_checkpoints.steps` and `--step`. Of each it uploads the model weights and every
other top-level file (configs, tokenizer, trainer_state.json); optimizer, scheduler, RNG
and data-loader state only with `return_checkpoints.optimizer: true` or `--optimizer`.
Blobs land in container `data` under

  yiming/small-vlm/runs/<runner>/<id>/<run>/checkpoint-<step>/<file>

one file at a time, each followed by a check that the blob's size matches and that its
bytes, read back, have the local file's sha256. A verified blob is marked as such, so a
rerun after an interruption skips it and resumes with the next file. The record of every
blob (path, size, sha256) goes to experiments/<id>/results/<run>/checkpoints.json, which
the runner commits with the evaluation outputs.

`fetch` reads those records and downloads each blob to
$VLM_RUNS_ROOT/returned/<runner>/<id>/<run>/checkpoint-<step>/ (or --dest), checking its
sha256 before moving it into place and skipping files already there.

Both need AZURE_SAS_TOKEN (a full SAS URL with write rights for upload), which
vlm_load_secrets fills from 1Password; the token never reaches argv or the output:

  REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
    uv run --no-sync python devtools/checkpoint_return.py upload <id> <run> <run dir>'
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from api_errors import public_error
from fetch_azure_assets import CONTAINER, Container, container_from_env, fetch, sha256_file

REPO = Path(__file__).resolve().parents[1]
RUNS_PREFIX = "yiming/small-vlm/runs"
MARKER = "checkpoint_complete.json"
RECORD = "checkpoints.json"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
STEP_RE = re.compile(r"^checkpoint-(\d+)$")
# Resume state rather than the model: uploaded only when the spec asks for optimizer state.
STATE_PATTERNS = (
    re.compile(r"^optimizer.*\.(pt|bin)$"),
    re.compile(r"^scheduler\.pt$"),
    re.compile(r"^rng_state.*\.pth$"),
    re.compile(r"^energon_state.*\.pt$"),
    re.compile(r"^training_args\.bin$"),
)


def is_state(name: str) -> bool:
    return any(pattern.match(name) for pattern in STATE_PATTERNS)


def checkpoints(run_dir: Path) -> dict[int, Path]:
    found = {}
    for path in run_dir.iterdir():
        match = STEP_RE.match(path.name)
        if match and path.is_dir():
            found[int(match.group(1))] = path
    return found


def select(run_dir: Path, steps: Iterable[int]) -> list[Path]:
    """The final checkpoint (newest complete one) plus the requested steps, oldest first."""
    found = checkpoints(run_dir)
    if not found:
        raise ValueError(f"no checkpoint-<step> directories in {run_dir}")
    complete = [step for step, path in found.items() if (path / MARKER).is_file()]
    chosen = {max(complete or found)}
    missing = sorted(set(steps) - set(found))
    if missing:
        raise ValueError(f"{run_dir} has no checkpoint for steps {missing}")
    chosen |= set(steps)
    return [found[step] for step in sorted(chosen)]


def files_to_upload(checkpoint: Path, optimizer: bool) -> list[Path]:
    files = []
    for path in sorted(checkpoint.iterdir()):
        if path.is_dir():
            print(f"  skipping subdirectory {path.name}/", flush=True)
        elif path.is_file() and (optimizer or not is_state(path.name)):
            files.append(path)
    return files


def blob_prefix(runner: str, exp_id: str, run: str) -> str:
    return f"{RUNS_PREFIX}/{runner}/{exp_id}/{run}"


def read_back_sha256(blob: Any) -> str:
    digest = hashlib.sha256()
    for chunk in blob.download_blob(max_concurrency=1).chunks():
        digest.update(chunk)
    return digest.hexdigest()


def upload_file(container: Container, path: Path, blob_name: str) -> dict[str, Any]:
    """Upload one file unless a verified copy is there; verify size and sha256 after."""
    size = path.stat().st_size
    sha256 = sha256_file(path)
    entry = {"blob": blob_name, "bytes": size, "sha256": sha256}
    blob = container.get_blob_client(blob_name)
    if blob.exists():
        props = blob.get_blob_properties()
        if props.size == size and (props.metadata or {}).get("verified_sha256") == sha256:
            print(f"  {path.name}: verified copy already uploaded", flush=True)
            return entry
    print(f"  {path.name}: uploading {size} bytes", flush=True)
    with path.open("rb") as handle:
        blob.upload_blob(
            handle, length=size, overwrite=True, max_concurrency=1, metadata={"sha256": sha256}
        )
    uploaded = blob.get_blob_properties().size
    if uploaded != size:
        raise ValueError(f"{blob_name}: uploaded size {uploaded} does not match {size}")
    actual = read_back_sha256(blob)
    if actual != sha256:
        raise ValueError(f"{blob_name}: sha256 read back {actual} does not match {sha256}")
    blob.set_blob_metadata({"sha256": sha256, "verified_sha256": sha256})
    print(f"  {path.name}: verified (size and sha256)", flush=True)
    return entry


def spec_request(root: Path, exp_id: str) -> tuple[list[int], bool]:
    """The spec's return_checkpoints: (extra steps, whether optimizer state goes too)."""
    text = (root / "experiments" / exp_id / "README.md").read_text()
    meta = yaml.safe_load(text.split("---", 2)[1]) or {}
    section = meta.get("return_checkpoints") or {}
    return [int(step) for step in section.get("steps") or []], bool(section.get("optimizer"))


def record_path(root: Path, exp_id: str, run: str) -> Path:
    return root / "experiments" / exp_id / "results" / run / RECORD


def upload(
    container: Container,
    root: Path,
    exp_id: str,
    run: str,
    run_dir: Path,
    runner: str,
    steps: Iterable[int] = (),
    optimizer: bool = False,
) -> Path:
    for label, name in (("runner", runner), ("run", run)):
        if not NAME_RE.match(name):
            raise ValueError(f"{label} {name!r} must be a lowercase name like delta or control")
    spec_steps, spec_optimizer = spec_request(root, exp_id)
    optimizer = optimizer or spec_optimizer
    prefix = blob_prefix(runner, exp_id, run)
    path = record_path(root, exp_id, run)
    record = json.loads(path.read_text()) if path.is_file() else {}
    record.update(
        {
            "runner": runner,
            "experiment": exp_id,
            "run": run,
            "container": CONTAINER,
            "prefix": prefix,
            "source": str(run_dir.resolve()),
        }
    )
    uploaded = record.setdefault("checkpoints", {})
    for checkpoint in select(run_dir, [*spec_steps, *steps]):
        print(f"{checkpoint} -> {CONTAINER}/{prefix}/{checkpoint.name}/", flush=True)
        files = {
            file.name: upload_file(container, file, f"{prefix}/{checkpoint.name}/{file.name}")
            for file in files_to_upload(checkpoint, optimizer)
        }
        uploaded[checkpoint.name] = {"optimizer": optimizer, "files": files}
        # Record after each checkpoint, so an interrupted upload keeps what it verified.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def fetch_returned(
    container: Container,
    root: Path,
    exp_id: str,
    dest_root: Path,
    runs: Iterable[str] = (),
    only: Iterable[str] = (),
    steps: Iterable[int] = (),
) -> list[Path]:
    """Download every recorded checkpoint of the experiment (or of `runs`), verified.

    `steps` keeps only those training steps, for an analysis that needs the final
    checkpoint on a disk that has no room for every milestone the run returned."""
    wanted, names, picked = set(runs), set(only), {int(step) for step in steps}
    records = sorted((root / "experiments" / exp_id / "results").glob(f"*/{RECORD}"))
    records = [r for r in records if not wanted or r.parent.name in wanted]
    if not records:
        raise ValueError(f"no {RECORD} under experiments/{exp_id}/results/ for {sorted(wanted)}")
    landed = []
    for record_file in records:
        record = json.loads(record_file.read_text())
        base = dest_root / record["runner"] / exp_id / record["run"]
        for checkpoint, entry in sorted(record["checkpoints"].items()):
            if picked and int(STEP_RE.match(checkpoint).group(1)) not in picked:
                continue
            dest = base / checkpoint
            got = 0
            for name, info in sorted(entry["files"].items()):
                if names and name not in names:
                    continue
                fetch(container, info["blob"], dest / name, info["sha256"])
                got += 1
            print(f"{dest}: {got} files verified", flush=True)
            landed.append(dest)
    if not landed:
        raise ValueError(f"no returned checkpoint for steps {sorted(picked)}")
    return landed


def redact(message: str) -> str:
    """Drop any SAS query string an SDK error might quote."""
    return re.sub(r"\?[^\s'\"]*sig=[^\s'\"]*", "?<sas>", message)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("upload", help="upload a run's checkpoints and record them in the spec")
    p.add_argument("id", help="experiment id (directory name)")
    p.add_argument("run", help="the run's name, as its arm in the spec's jobs: list")
    p.add_argument("run_dir", type=Path, help="the trainer.output_dir holding checkpoint-<step>/")
    p.add_argument("--step", type=int, action="append", default=[], help="also this step")
    p.add_argument("--optimizer", action="store_true", help="also optimizer and resume state")
    p.add_argument("--runner", default=os.environ.get("VLM_RUNNER"), help="default $VLM_RUNNER")
    p = sub.add_parser("fetch", help="download an experiment's returned checkpoints, verified")
    p.add_argument("id", help="experiment id (directory name)")
    p.add_argument("--run", action="append", default=[], help="only this run (repeat)")
    p.add_argument("--file", action="append", default=[], help="only this file name (repeat)")
    p.add_argument("--step", type=int, action="append", default=[], help="only this step (repeat)")
    default_dest = os.environ.get("VLM_RUNS_ROOT")
    p.add_argument(
        "--dest",
        type=Path,
        default=Path(default_dest, "returned") if default_dest else None,
        help="default $VLM_RUNS_ROOT/returned",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "upload":
            if not args.runner:
                parser.error("set VLM_RUNNER or --runner")
            path = upload(
                container_from_env(),
                REPO,
                args.id,
                args.run,
                args.run_dir,
                args.runner,
                args.step,
                args.optimizer,
            )
            print(f"recorded in {path.relative_to(REPO)}; commit it with the results")
        else:
            if args.dest is None:
                parser.error("set VLM_RUNS_ROOT (source devtools/cluster_env.sh) or --dest")
            fetch_returned(
                container_from_env(), REPO, args.id, args.dest, args.run, args.file, args.step
            )
    except Exception as error:  # noqa: BLE001  # report without a traceback that could quote the SAS
        print(f"{type(error).__name__}: {redact(str(error))}", file=sys.stderr)
        # The receipt to quote on a PR: status and classes, none of the SDK's text.
        print(f"public-error: {json.dumps(public_error(error), sort_keys=True)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
