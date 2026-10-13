"""Load API keys from 1Password into this process (docs/running-experiments.md#secrets).

The Python counterpart of `vlm_load_secrets` in devtools/secrets.sh, for login-node tools
such as `experiments.py wandb`: with a service-account token ($OP_SERVICE_ACCOUNT_TOKEN,
else the file $VLM_OP_TOKEN_FILE, default ~/.config/op/runners-token) and the `op` CLI, it
resolves each requested secret the environment lacks with `op read`, using its reference
in $VLM_OP_ENV_FILE (default devtools/runner-secrets.env), and puts it into `os.environ`.
Without a token it does nothing, and the caller falls back to whatever the environment
holds.

The token reaches `op` only through its environment and values only through a pipe;
nothing is written to disk, and messages name keys, never values.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, MutableMapping
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOKEN_FILE = Path("~/.config/op/runners-token")
TEMPLATE = REPO / "devtools" / "runner-secrets.env"
TIMEOUT_S = 60
_REFERENCE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(op://\S+)\s*$")

Runner = Callable[..., subprocess.CompletedProcess[str]]


def op_bin(environ: MutableMapping[str, str] = os.environ) -> str | None:
    explicit = environ.get("VLM_OP")
    if explicit:
        return shutil.which(explicit)
    found = shutil.which("op")
    if found:
        return found
    local = Path("~/.local/bin/op").expanduser()
    return str(local) if os.access(local, os.X_OK) else None


def read_token(environ: MutableMapping[str, str] = os.environ) -> str | None:
    token = environ.get("OP_SERVICE_ACCOUNT_TOKEN", "").strip()
    if token:
        return token
    path = Path(environ.get("VLM_OP_TOKEN_FILE") or TOKEN_FILE).expanduser()
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def references(path: Path) -> dict[str, str]:
    """The `NAME=op://...` secret references of an `op run --env-file` template."""
    found = {}
    for line in path.read_text().splitlines():
        match = _REFERENCE.match(line)
        if match:
            found[match[1]] = match[2]
    return found


def load_secrets(
    names: Iterable[str],
    environ: MutableMapping[str, str] = os.environ,
    run: Runner = subprocess.run,
    warn: Callable[[str], None] = lambda message: None,
    binary: str | None = None,
) -> list[str]:
    """Fill the requested secrets the environment lacks from 1Password; return the names set."""
    wanted = [name for name in names if not environ.get(name)]
    if not wanted:
        return []
    token = read_token(environ)
    if not token:
        return []
    binary = binary or op_bin(environ)
    if not binary:
        warn("found a 1Password token but no op CLI; using the environment")
        return []
    template = Path(environ.get("VLM_OP_ENV_FILE") or TEMPLATE)
    try:
        refs = references(template)
    except OSError:
        warn(f"no secret-reference template {template}; using the environment")
        return []
    loaded = []
    for name in wanted:
        if name not in refs:
            continue
        try:
            result = run(
                [binary, "read", "--no-newline", refs[name]],
                env={**environ, "OP_SERVICE_ACCOUNT_TOKEN": token},
                capture_output=True,
                text=True,
                check=False,
                timeout=TIMEOUT_S,
            )
        except (OSError, subprocess.SubprocessError) as error:
            warn(f"op failed for {name} ({type(error).__name__}); using the environment")
            continue
        if result.returncode != 0 or not result.stdout:
            warn(f"op could not read {name}; using the environment")
            continue
        environ[name] = result.stdout
        loaded.append(name)
    return loaded
