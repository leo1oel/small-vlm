"""Tests for how launchers get their API keys and W&B settings (devtools/secrets.sh,
devtools/wandb_env.sh, devtools/bws_secrets.py).

A fake `bws` stands in for Bitwarden: it records its command line and whether the access
token reached it, and prints the project's secrets the way `bws secret list --output env`
(or `--output json`) does. No test touches the network or a real token.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DEVTOOLS = REPO / "devtools"
TOKEN = "0.machine-account-token-for-tests"
SECRETS = {
    "WANDB_API_KEY": "wandb-secret-value-123",
    "AZURE_OPENAI_API_KEY": "azure-secret-value-456",
    "AZURE_SAS_TOKEN": "https://acct.blob.core.windows.net/data?sv=2024&sig=a%2Bb&se=x",
}
PROJECT = "516707fb-4114-435f-9670-b4e000d55af3"

_spec = importlib.util.spec_from_file_location("bws_secrets", DEVTOOLS / "bws_secrets.py")
assert _spec is not None and _spec.loader is not None
bws_secrets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bws_secrets)


@pytest.fixture
def fake_bws(tmp_path: Path) -> Path:
    """An executable `bws` that logs argv and token presence to bws.log."""
    log = tmp_path / "bws.log"
    script = tmp_path / "bws"
    env_lines = "\n".join(f'{k}="{v}"' for k, v in SECRETS.items())
    json_listing = json.dumps([{"key": k, "value": v} for k, v in SECRETS.items()])
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "argv=$* token=${{BWS_ACCESS_TOKEN:+set}}" >> "{log}"\n'
        f'[[ "${{BWS_ACCESS_TOKEN:-}}" == "{TOKEN}" ]] || {{ echo "bad token" >&2; exit 1; }}\n'
        f'[[ "$3" == "{PROJECT}" ]] || {{ echo "no such project" >&2; exit 1; }}\n'
        'if [[ "$5" == json ]]; then\n'
        f"  cat <<'EOF'\n{json_listing}\nEOF\n"
        "else\n"
        f"  cat <<'EOF'\n{env_lines}\nEOF\n"
        "fi\n"
    )
    script.chmod(0o755)
    return script


def _shell(script: str, tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run `script` after sourcing cluster_env.sh, with a clean environment and HOME."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    base = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "REPO": str(REPO),
        "VLM_SCRATCH": str(tmp_path / "scratch"),
        "VLM_ENV_FILE": str(tmp_path / "missing.env"),
    }
    return subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "$REPO/devtools/cluster_env.sh"; {script}'],
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def _no_values(*texts: str) -> None:
    for text in texts:
        for value in (*SECRETS.values(), TOKEN):
            assert value not in text


# --- vlm_load_secrets ----------------------------------------------------------------------


def test_bitwarden_secrets_reach_the_job_without_leaking(tmp_path, fake_bws):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    result = _shell(
        "vlm_load_secrets WANDB_API_KEY AZURE_SAS_TOKEN; "
        'printf "%s\\n" "$WANDB_API_KEY" "$AZURE_SAS_TOKEN" > "$OUT"; '
        'echo "exported-token=${BWS_ACCESS_TOKEN:+yes}"',
        tmp_path,
        VLM_BWS=str(fake_bws),
        VLM_BWS_TOKEN_FILE=str(token_file),
        OUT=str(tmp_path / "out"),
    )
    assert result.returncode == 0, result.stderr
    # Values with &, =, % and ? survive the parse exactly.
    assert (tmp_path / "out").read_text().splitlines() == [
        SECRETS["WANDB_API_KEY"],
        SECRETS["AZURE_SAS_TOKEN"],
    ]
    assert "exported-token=\n" in result.stdout  # the token is not exported to the job
    assert "3 secrets from Bitwarden" in result.stderr
    _no_values(result.stdout, result.stderr)
    log = (tmp_path / "bws.log").read_text()
    assert f"argv=secret list {PROJECT} --output env --color no token=set" in log
    _no_values(log)  # neither the token nor a value is ever on bws's command line


def test_the_environment_wins_over_bitwarden(tmp_path, fake_bws):
    result = _shell(
        'vlm_load_secrets; echo "key=$WANDB_API_KEY azure=$AZURE_OPENAI_API_KEY"',
        tmp_path,
        VLM_BWS=str(fake_bws),
        BWS_ACCESS_TOKEN=TOKEN,
        WANDB_API_KEY="my-own-key",
    )
    assert result.returncode == 0, result.stderr
    assert f"key=my-own-key azure={SECRETS['AZURE_OPENAI_API_KEY']}" in result.stdout


def test_without_bitwarden_the_env_file_is_sourced_as_before(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("WANDB_API_KEY=from-dotenv\nPLAIN=1\n")
    result = _shell(
        "vlm_load_secrets WANDB_API_KEY; bash -c 'echo \"child=$WANDB_API_KEY $PLAIN\"'",
        tmp_path,
        VLM_ENV_FILE=str(env_file),
    )
    assert result.returncode == 0, result.stderr
    assert "child=from-dotenv 1" in result.stdout  # exported, like `set -a; source .env`


def test_a_failing_bws_falls_back_to_the_env_file(tmp_path, fake_bws):
    env_file = tmp_path / ".env"
    env_file.write_text("WANDB_API_KEY=from-dotenv\n")
    result = _shell(
        'vlm_load_secrets WANDB_API_KEY; echo "key=$WANDB_API_KEY"',
        tmp_path,
        VLM_BWS=str(fake_bws),
        BWS_ACCESS_TOKEN="revoked-token",
        VLM_ENV_FILE=str(env_file),
    )
    assert result.returncode == 0, result.stderr
    assert "key=from-dotenv" in result.stdout
    assert "falling back to .env" in result.stderr


def test_a_missing_required_secret_fails_by_name(tmp_path):
    result = _shell("vlm_load_secrets AZURE_OPENAI_API_KEY; echo unreachable", tmp_path)
    assert result.returncode == 1
    assert "missing AZURE_OPENAI_API_KEY" in result.stderr
    assert "unreachable" not in result.stdout
    assert _shell("vlm_load_secrets; echo fine", tmp_path).stdout.strip() == "fine"


def test_no_launcher_sources_dotenv_directly():
    for launcher in sorted(DEVTOOLS.glob("*.slurm")):
        text = launcher.read_text()
        assert "source .env" not in text, launcher.name
        if "vlm_load_secrets" in text or "vlm_wandb_env" in text:
            assert "cluster_env.sh" in text, launcher.name


def test_no_training_launcher_forces_offline_logging():
    for launcher in sorted(DEVTOOLS.glob("train_*.slurm")):
        assert "WANDB_MODE=offline" not in launcher.read_text(), launcher.name


# --- vlm_wandb_env -------------------------------------------------------------------------

_SHOW = 'for v in WANDB_MODE WANDB_NAME WANDB_RUN_GROUP WANDB_TAGS WANDB_ENTITY WANDB_PROJECT WANDB_DIR WANDB_RUN_ID; do echo "$v=${!v:-}"; done'


def _wandb_env(tmp_path: Path, call: str, **env: str) -> dict[str, str]:
    result = _shell(f"{call}; {_SHOW}", tmp_path, **env)
    assert result.returncode == 0, result.stderr
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def test_runs_are_named_after_the_experiment_and_arm(tmp_path):
    env = _wandb_env(
        tmp_path,
        f'vlm_wandb_env "{tmp_path}/run" direct-ce-full legacy-group',
        VLM_EXPERIMENT="2026-10-11-demo",
        VLM_ARM="ce",
        WANDB_API_KEY="k",
        VLM_RUNNER="delta",
    )
    assert env["WANDB_NAME"] == "2026-10-11-demo/ce"
    assert env["WANDB_RUN_GROUP"] == "2026-10-11-demo"
    assert env["WANDB_TAGS"] == "2026-10-11-demo,arm:ce,cluster:tillicum,runner:delta"
    assert env["WANDB_ENTITY"] == "leonardo666-tsinghua-university"
    assert env["WANDB_PROJECT"] == "small-vlm"
    assert env["WANDB_MODE"] == "online"  # Tillicum's profile
    assert env["WANDB_DIR"] == f"{tmp_path}/run"
    # An online run's id is fixed by its directory and name, so a requeue resumes it.
    again = _wandb_env(
        tmp_path,
        f'vlm_wandb_env "{tmp_path}/run" direct-ce-full',
        VLM_EXPERIMENT="2026-10-11-demo",
        VLM_ARM="ce",
        WANDB_API_KEY="k",
    )
    assert again["WANDB_RUN_ID"] == env["WANDB_RUN_ID"] and len(env["WANDB_RUN_ID"]) == 16


def test_without_an_experiment_the_legacy_name_and_group_stay(tmp_path):
    env = _wandb_env(
        tmp_path, f'vlm_wandb_env "{tmp_path}/run" direct-ce-full legacy-group', WANDB_API_KEY="k"
    )
    assert env["WANDB_NAME"] == "direct-ce-full"
    assert env["WANDB_RUN_GROUP"] == "legacy-group"


def test_online_logging_without_a_key_falls_back_to_offline(tmp_path):
    env = _wandb_env(tmp_path, f'vlm_wandb_env "{tmp_path}/run" arm')
    assert env["WANDB_MODE"] == "offline"
    assert env["WANDB_RUN_ID"] == ""  # offline runs keep W&B's own unique id
    assert (
        _wandb_env(tmp_path, f'vlm_wandb_env "{tmp_path}/run" arm', WANDB_MODE="disabled")[
            "WANDB_MODE"
        ]
        == "disabled"
    )


# --- devtools/bws_secrets.py ---------------------------------------------------------------


def test_python_loader_fills_only_missing_keys(fake_bws, tmp_path):
    environ = {"BWS_ACCESS_TOKEN": TOKEN, "AZURE_SAS_TOKEN": "mine", "PATH": os.environ["PATH"]}
    messages: list[str] = []
    loaded = bws_secrets.load_secrets(
        ["WANDB_API_KEY", "AZURE_SAS_TOKEN", "NOT_IN_PROJECT"],
        environ=environ,
        warn=messages.append,
        project_id=PROJECT,
        binary=str(fake_bws),
    )
    assert loaded == ["WANDB_API_KEY"]
    assert environ["WANDB_API_KEY"] == SECRETS["WANDB_API_KEY"]
    assert environ["AZURE_SAS_TOKEN"] == "mine"
    log = (tmp_path / "bws.log").read_text()
    assert "--output json" in log and "token=set" in log
    _no_values(log, *messages)


def test_python_loader_is_quiet_without_bitwarden(tmp_path):
    environ = {"VLM_BWS_TOKEN_FILE": str(tmp_path / "none")}
    assert (
        bws_secrets.load_secrets(
            ["WANDB_API_KEY"], environ=environ, project_id=PROJECT, binary="bws"
        )
        == []
    )
    assert "WANDB_API_KEY" not in environ


def test_python_loader_reads_the_project_id_from_the_cluster_profile(monkeypatch):
    monkeypatch.delenv("VLM_BWS_PROJECT_ID", raising=False)
    monkeypatch.delenv("VLM_CLUSTER", raising=False)
    assert bws_secrets.profile_project_id(REPO) == PROJECT


def test_python_loader_survives_a_failing_bws(fake_bws):
    messages: list[str] = []
    environ = {"BWS_ACCESS_TOKEN": "revoked"}
    assert (
        bws_secrets.load_secrets(
            ["WANDB_API_KEY"],
            environ=environ,
            warn=messages.append,
            project_id=PROJECT,
            binary=str(fake_bws),
        )
        == []
    )
    assert messages and "could not read project" in messages[0]


def test_module_runs_from_a_clean_interpreter():
    """experiments.py imports it lazily; it must import with nothing but the stdlib."""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import bws_secrets",
            str(DEVTOOLS),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
