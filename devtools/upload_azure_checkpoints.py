"""Copy Tillicum-only checkpoints and evaluation sets to Azure for fetch_azure_assets.py.

Each checkpoint is named by its path under VLM_CHECKPOINTS (the Tillicum layout) and lands
at yiming/small-vlm/vision-distill-stage1/<name>/ in the container `data`, beside the
copies `fetch_azure_assets.py` already pins, so another cluster (or Tillicum after a
scrubbed purge) gets it back with `fetch_azure_assets.py --only <set>` in the same place.
A run's own checkpoints go back through `checkpoint_return.py` instead; this is for inputs
that exist only on Tillicum.

Only the files a run or an analysis reads are copied (the model, its configs and
tokenizer files), never optimizer, scheduler, RNG, loader or trainer state. Each file goes
through `checkpoint_return.upload_file`: one connection, then the blob's size and the
sha256 of its bytes read back must match the local file, and a verified blob is skipped on
a rerun. The hashes go to --pins as JSON in the shape of `fetch_azure_assets.CHECKPOINTS`.

`--artifact <dir> <name>` instead uploads every file of an evaluation-set directory to
yiming/small-vlm/artifacts/<name>/ the same way, plus a `sha256sums.json` listing each
file's sha256, which fetch_azure_assets.py pins and checks every file against (for sets
whose own manifest records no hashes, such as ReCap-256). `--artifact-files <listing.json>
<name>` does the same for files that sit in no directory of their own, from a JSON object of
{name under artifacts/<name>/: local path}, such as the ImageNet-100 subset that
`stage_imagenet100.py` lists inside the full ImageNet.

  REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
    uv run --no-sync python devtools/upload_azure_checkpoints.py --pins pins.json \\
      precision-controls-20261006/control/fp32/full/checkpoint-22667'

Run it from a login node, one transfer at a time. Needs AZURE_SAS_TOKEN (a full SAS URL
with write rights), which vlm_load_secrets fills from 1Password; it is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from checkpoint_return import redact, upload_file
from fetch_azure_assets import ARTIFACTS_PREFIX, CHECKPOINTS_PREFIX, container_from_env, sha256_file

# What a caption VLM or a Stage-1 student is loaded from, when present.
READ_FILES = (
    "model.safetensors",
    "vision_distill_config.json",
    "config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def upload_checkpoint(container: Any, root: Path, name: str) -> dict[str, str]:
    """Upload one checkpoint's read files and return {file: sha256}, all verified."""
    source = root / name
    files = [file for file in READ_FILES if (source / file).is_file()]
    if "model.safetensors" not in files:
        raise FileNotFoundError(f"{source} has no model.safetensors")
    print(f"{source} -> {CHECKPOINTS_PREFIX}/{name}/", flush=True)
    return {
        file: upload_file(container, source / file, f"{CHECKPOINTS_PREFIX}/{name}/{file}")["sha256"]
        for file in files
    }


def upload_artifact(container: Any, directory: Path, name: str) -> dict[str, str]:
    """Upload every file of `directory` and its sha256sums.json; return {file: sha256}."""
    files = {path.name: path for path in sorted(directory.iterdir()) if path.is_file()}
    return upload_files(container, files, name, str(directory))


def upload_files(container: Any, files: dict[str, Path], name: str, source: str) -> dict[str, str]:
    """Upload each file to artifacts/<name>/<its relative name>, then a sha256sums.json
    listing them; return {relative name: sha256}."""
    if not files or "sha256sums.json" in files:
        raise ValueError(f"{source} is empty or already holds a sha256sums.json")
    sums = {file: sha256_file(path) for file, path in files.items()}
    prefix = f"{ARTIFACTS_PREFIX}/{name}"
    print(f"{source} ({len(files)} files) -> {prefix}/", flush=True)
    for file, path in files.items():
        upload_file(container, path, f"{prefix}/{file}")
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "sha256sums.json"
        listing.write_text(json.dumps(sums, indent=2, sort_keys=True) + "\n")
        entry = upload_file(container, listing, f"{prefix}/sha256sums.json")
    print(f"sha256sums.json sha256 {entry['sha256']}", flush=True)
    return {"sha256sums.json": entry["sha256"], **sums}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help="checkpoint paths under --checkpoints-root")
    parser.add_argument("--artifact", nargs=2, metavar=("DIR", "NAME"), help="an evaluation set")
    parser.add_argument(
        "--artifact-files",
        nargs=2,
        metavar=("LISTING", "NAME"),
        help="an evaluation set listed as JSON {name: local path}",
    )
    parser.add_argument("--checkpoints-root", default=os.environ.get("VLM_CHECKPOINTS"))
    parser.add_argument("--pins", type=Path, required=True, help="JSON file the hashes go to")
    args = parser.parse_args()
    if not args.names and not args.artifact and not args.artifact_files:
        parser.error("name checkpoints, --artifact or --artifact-files")
    if args.names and not args.checkpoints_root:
        parser.error("set VLM_CHECKPOINTS (source devtools/cluster_env.sh) or --checkpoints-root")
    pins = json.loads(args.pins.read_text()) if args.pins.is_file() else {}
    try:
        container = container_from_env()
        if args.artifact:
            directory, name = args.artifact
            pins[f"artifacts/{name}"] = upload_artifact(container, Path(directory), name)
            args.pins.write_text(json.dumps(pins, indent=2) + "\n")
        if args.artifact_files:
            listing, name = args.artifact_files
            files = {
                file: Path(path) for file, path in json.loads(Path(listing).read_text()).items()
            }
            pins[f"artifacts/{name}"] = upload_files(container, files, name, listing)
            args.pins.write_text(json.dumps(pins, indent=2) + "\n")
        for name in args.names:
            name = name.strip("/")
            pins[name] = upload_checkpoint(container, Path(args.checkpoints_root), name)
            args.pins.write_text(json.dumps(pins, indent=2) + "\n")
    except Exception as error:  # noqa: BLE001  # report without a traceback that could quote the SAS
        print(f"{type(error).__name__}: {redact(str(error))}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
