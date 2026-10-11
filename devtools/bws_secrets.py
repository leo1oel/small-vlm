"""Load API keys from Bitwarden Secrets Manager into this process (docs/running-experiments.md#secrets).

The Python counterpart of `vlm_load_secrets` in devtools/secrets.sh, for login-node tools
such as `experiments.py wandb`: with an access token ($BWS_ACCESS_TOKEN, else the file
$VLM_BWS_TOKEN_FILE, default ~/.config/bws/token) and the `bws` CLI, it reads the cluster
profile's project ($VLM_BWS_PROJECT_ID, else the value devtools/clusters/$VLM_CLUSTER.sh
sets) and puts each requested secret the environment lacks into `os.environ`. Without
Bitwarden it does nothing, and the caller falls back to whatever the environment holds.

The token reaches `bws` only through its environment and values only through a pipe;
nothing is written to disk, and messages name keys, never values.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable, Iterable, MutableMapping
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOKEN_FILE = Path("~/.config/bws/token")
TIMEOUT_S = 60

Runner = Callable[..., subprocess.CompletedProcess[str]]


def bws_bin() -> str | None:
    explicit = os.environ.get("VLM_BWS")
    if explicit:
        return shutil.which(explicit)
    found = shutil.which("bws")
    if found:
        return found
    local = Path("~/.local/bin/bws").expanduser()
    return str(local) if os.access(local, os.X_OK) else None


def read_token(environ: MutableMapping[str, str] = os.environ) -> str | None:
    token = environ.get("BWS_ACCESS_TOKEN", "").strip()
    if token:
        return token
    path = Path(environ.get("VLM_BWS_TOKEN_FILE") or TOKEN_FILE).expanduser()
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def profile_project_id(root: Path = REPO, run: Runner = subprocess.run) -> str:
    """$VLM_BWS_PROJECT_ID, else the value the cluster profile sets ('' when none)."""
    explicit = os.environ.get("VLM_BWS_PROJECT_ID", "").strip()
    if explicit:
        return explicit
    result = run(
        ["bash", "-c", 'source "$REPO/devtools/cluster_env.sh" && printf %s "$VLM_BWS_PROJECT_ID"'],
        env={**os.environ, "REPO": str(root)},
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def load_secrets(
    names: Iterable[str],
    environ: MutableMapping[str, str] = os.environ,
    run: Runner = subprocess.run,
    warn: Callable[[str], None] = lambda message: None,
    project_id: str | None = None,
    binary: str | None = None,
) -> list[str]:
    """Fill the requested secrets the environment lacks from Bitwarden; return the names set."""
    wanted = [name for name in names if not environ.get(name)]
    if not wanted:
        return []
    token = read_token(environ)
    binary = binary or bws_bin()
    project_id = project_id if project_id is not None else profile_project_id(run=run)
    if not (token and binary and project_id):
        return []
    try:
        result = run(
            [binary, "secret", "list", project_id, "--output", "json", "--color", "no"],
            env={**environ, "BWS_ACCESS_TOKEN": token},
            capture_output=True,
            text=True,
            check=False,
            timeout=TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as error:
        warn(f"bws failed ({type(error).__name__}); using the environment")
        return []
    if result.returncode != 0:
        warn(f"bws could not read project {project_id}; using the environment")
        return []
    try:
        secrets = {item["key"]: item["value"] for item in json.loads(result.stdout)}
    except (ValueError, KeyError, TypeError):
        warn("bws returned an unreadable listing; using the environment")
        return []
    loaded = []
    for name in wanted:
        if secrets.get(name):
            environ[name] = secrets[name]
            loaded.append(name)
    return loaded
