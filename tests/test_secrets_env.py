"""Tests for how launchers get their API keys and W&B settings (devtools/secrets.sh,
devtools/wandb_env.sh, devtools/op_secrets.py).

A fake `op` stands in for 1Password: it records its command line and whether the
service-account token reached it, resolves the `op://small-vlm-runners/<NAME>/password`
references of an env file for `op run --env-file`, and prints one secret for `op read`.
No test touches the network or a real token.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DEVTOOLS = REPO / "devtools"
TEMPLATE = DEVTOOLS / "runner-secrets.env"
TOKEN = "ops_service-account-token-for-tests"
SECRETS = {
    "WANDB_API_KEY": "wandb-secret-value-123",
    "AZURE_OPENAI_API_KEY": "azure-secret-value-456",
    "AZURE_SAS_TOKEN": "https://acct.blob.core.windows.net/data?sv=2024&sig=a%2Bb&se=x",
}
RUNNER_SECRETS = [
    "WANDB_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_DEPLOYMENT",
    "AZURE_OPENAI_API_VERSION",
    "CAPARENA_JUDGE_PROVIDER",
    "CAPARENA_JUDGE_MODEL",
    "CAPARENA_CONTENT_POLICY_HANDLING",
    "AZURE_SAS_TOKEN",
]

_spec = importlib.util.spec_from_file_location("op_secrets", DEVTOOLS / "op_secrets.py")
assert _spec is not None and _spec.loader is not None
op_secrets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(op_secrets)


@pytest.fixture
def fake_op(tmp_path: Path) -> Path:
    """An executable `op` that logs argv and token presence to op.log.

    Items missing from SECRETS resolve to an empty value, as if the vault left them blank.
    """
    log = tmp_path / "op.log"
    script = tmp_path / "op"
    lookup = "\n".join(f'    {k}) printf %s "{v}" ;;' for k, v in SECRETS.items())
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "argv=$* token=${{OP_SERVICE_ACCOUNT_TOKEN:+set}}" >> "{log}"\n'
        f'[[ "${{OP_SERVICE_ACCOUNT_TOKEN:-}}" == "{TOKEN}" ]] || {{ echo "bad token" >&2; exit 1; }}\n'
        "secret() {\n"
        '  [[ "$1" =~ ^op://small-vlm-runners/([A-Z_]+)/password$ ]] || { echo "bad ref" >&2; exit 1; }\n'
        '  case "${BASH_REMATCH[1]}" in\n'
        f"{lookup}\n"
        "  esac\n"
        "}\n"
        'if [[ "$1" == read ]]; then secret "$3"; exit; fi\n'
        '[[ "$1 $2 $4 $5" == "run --env-file --no-masking --" ]] || { echo "usage" >&2; exit 2; }\n'
        "while IFS= read -r line; do\n"
        '  [[ "$line" =~ ^([A-Z_]+)=(op://.*)$ ]] || continue\n'
        '  export "${BASH_REMATCH[1]}=$(secret "${BASH_REMATCH[2]}")"\n'
        'done < "$3"\n'
        'shift 5; exec "$@"\n'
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


# --- the reference template ----------------------------------------------------------------


def test_the_template_references_every_runner_secret_and_no_value():
    refs = op_secrets.references(TEMPLATE)
    assert list(refs) == RUNNER_SECRETS
    assert all(ref == f"op://small-vlm-runners/{name}/password" for name, ref in refs.items())
    body = [line for line in TEMPLATE.read_text().splitlines() if line and line[0] != "#"]
    assert len(body) == len(RUNNER_SECRETS)


# --- vlm_load_secrets ----------------------------------------------------------------------


def test_1password_secrets_reach_the_job_without_leaking(tmp_path, fake_op):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    result = _shell(
        "vlm_load_secrets WANDB_API_KEY AZURE_SAS_TOKEN; "
        'printf "%s\\n" "$WANDB_API_KEY" "$AZURE_SAS_TOKEN" > "$OUT"; '
        'echo "exported-token=${OP_SERVICE_ACCOUNT_TOKEN:+yes} endpoint=${AZURE_OPENAI_ENDPOINT-unset}"',
        tmp_path,
        VLM_OP=str(fake_op),
        VLM_OP_TOKEN_FILE=str(token_file),
        OUT=str(tmp_path / "out"),
    )
    assert result.returncode == 0, result.stderr
    # Values with &, =, % and ? survive the parse exactly.
    assert (tmp_path / "out").read_text().splitlines() == [
        SECRETS["WANDB_API_KEY"],
        SECRETS["AZURE_SAS_TOKEN"],
    ]
    # The token is not exported to the job, and an empty item does not set its variable.
    assert "exported-token= endpoint=unset\n" in result.stdout
    assert "exported 3 secrets from 1Password" in result.stderr
    _no_values(result.stdout, result.stderr)
    log = (tmp_path / "op.log").read_text()
    assert f"argv=run --env-file {TEMPLATE} --no-masking -- bash -c" in log
    assert "token=set" in log
    _no_values(log)  # neither the token nor a value is ever on op's command line


def test_the_default_token_file_is_read(tmp_path, fake_op):
    token_file = tmp_path / "home" / ".config" / "op" / "runners-token"
    token_file.parent.mkdir(parents=True)
    token_file.write_text(TOKEN)
    result = _shell(
        'vlm_load_secrets WANDB_API_KEY; echo "len=${#WANDB_API_KEY}"',
        tmp_path,
        VLM_OP=str(fake_op),
    )
    assert result.returncode == 0, result.stderr
    assert f"len={len(SECRETS['WANDB_API_KEY'])}" in result.stdout


def test_the_environment_wins_over_1password(tmp_path, fake_op):
    result = _shell(
        'vlm_load_secrets; echo "key=$WANDB_API_KEY azure=$AZURE_OPENAI_API_KEY"',
        tmp_path,
        VLM_OP=str(fake_op),
        OP_SERVICE_ACCOUNT_TOKEN=TOKEN,
        WANDB_API_KEY="my-own-key",
    )
    assert result.returncode == 0, result.stderr
    assert f"key=my-own-key azure={SECRETS['AZURE_OPENAI_API_KEY']}" in result.stdout


def test_without_a_token_the_env_file_is_sourced_as_before(tmp_path, fake_op):
    env_file = tmp_path / ".env"
    env_file.write_text("WANDB_API_KEY=from-dotenv\nPLAIN=1\n")
    result = _shell(
        "vlm_load_secrets WANDB_API_KEY; bash -c 'echo \"child=$WANDB_API_KEY $PLAIN\"'",
        tmp_path,
        VLM_OP=str(fake_op),
        VLM_ENV_FILE=str(env_file),
    )
    assert result.returncode == 0, result.stderr
    assert "child=from-dotenv 1" in result.stdout  # exported, like `set -a; source .env`
    assert not (tmp_path / "op.log").exists()


def test_a_failing_op_fails_with_the_reason(tmp_path, fake_op):
    env_file = tmp_path / ".env"
    env_file.write_text("WANDB_API_KEY=from-dotenv\n")
    result = _shell(
        "vlm_load_secrets WANDB_API_KEY; echo unreachable",
        tmp_path,
        VLM_OP=str(fake_op),
        OP_SERVICE_ACCOUNT_TOKEN="revoked-token",
        VLM_ENV_FILE=str(env_file),
    )
    assert result.returncode == 1
    assert "unreachable" not in result.stdout
    assert "op could not resolve" in result.stderr


def test_a_token_without_op_fails_with_the_reason(tmp_path):
    result = _shell(
        "vlm_load_secrets; echo unreachable",
        tmp_path,
        VLM_OP=str(tmp_path / "no-such-op"),
        OP_SERVICE_ACCOUNT_TOKEN=TOKEN,
    )
    assert result.returncode == 1
    assert "no op CLI" in result.stderr
    _no_values(result.stderr)


def test_a_missing_required_secret_fails_by_name(tmp_path):
    result = _shell("vlm_load_secrets AZURE_OPENAI_API_KEY; echo unreachable", tmp_path)
    assert result.returncode == 1
    assert "no 1Password token" in result.stderr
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


def test_every_training_launcher_loads_the_secrets():
    """A launcher that loaded them only for online W&B left a streaming run without
    AZURE_SAS_TOKEN on a cluster that logs offline."""
    for launcher in sorted([*DEVTOOLS.glob("train_*.slurm"), *DEVTOOLS.glob("stage1_*.slurm")]):
        text = launcher.read_text()
        assert "vlm_wandb_env" in text or "vlm_load_secrets" in text, launcher.name
    benchmark = (DEVTOOLS / "benchmark_training_throughput.slurm").read_text()
    assert "vlm_wandb_env" in benchmark and "AZURE_BLOB_ENDPOINT" not in benchmark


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


def test_offline_logging_still_loads_the_secrets(tmp_path, fake_op):
    result = _shell(
        f'vlm_wandb_env "{tmp_path}/run" arm; echo "mode=$WANDB_MODE sas=${{#AZURE_SAS_TOKEN}}"',
        tmp_path,
        VLM_OP=str(fake_op),
        OP_SERVICE_ACCOUNT_TOKEN=TOKEN,
        VLM_WANDB_MODE="offline",
    )
    assert result.returncode == 0, result.stderr
    assert f"mode=offline sas={len(SECRETS['AZURE_SAS_TOKEN'])}" in result.stdout
    _no_values(result.stdout, result.stderr)


# --- devtools/op_secrets.py ---------------------------------------------------------------


def test_python_loader_fills_only_missing_keys(fake_op, tmp_path):
    environ = {
        "OP_SERVICE_ACCOUNT_TOKEN": TOKEN,
        "AZURE_SAS_TOKEN": "mine",
        "PATH": os.environ["PATH"],
    }
    messages: list[str] = []
    loaded = op_secrets.load_secrets(
        ["WANDB_API_KEY", "AZURE_SAS_TOKEN", "NOT_IN_TEMPLATE"],
        environ=environ,
        warn=messages.append,
        binary=str(fake_op),
    )
    assert loaded == ["WANDB_API_KEY"]
    assert environ["WANDB_API_KEY"] == SECRETS["WANDB_API_KEY"]
    assert environ["AZURE_SAS_TOKEN"] == "mine"
    log = (tmp_path / "op.log").read_text()
    assert "argv=read --no-newline op://small-vlm-runners/WANDB_API_KEY/password token=set" in log
    _no_values(log, *messages)


def test_python_loader_reads_the_token_file(fake_op, tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    environ = {"VLM_OP_TOKEN_FILE": str(token_file)}
    assert op_secrets.load_secrets(["WANDB_API_KEY"], environ=environ, binary=str(fake_op)) == [
        "WANDB_API_KEY"
    ]


def test_python_loader_is_quiet_without_a_token(tmp_path):
    environ = {"VLM_OP_TOKEN_FILE": str(tmp_path / "none")}
    messages: list[str] = []
    assert (
        op_secrets.load_secrets(
            ["WANDB_API_KEY"], environ=environ, warn=messages.append, binary="op"
        )
        == []
    )
    assert "WANDB_API_KEY" not in environ and not messages


def test_python_loader_survives_a_failing_op(fake_op):
    messages: list[str] = []
    environ = {"OP_SERVICE_ACCOUNT_TOKEN": "revoked"}
    assert (
        op_secrets.load_secrets(
            ["WANDB_API_KEY"], environ=environ, warn=messages.append, binary=str(fake_op)
        )
        == []
    )
    assert messages and "could not read WANDB_API_KEY" in messages[0]
    _no_values(*messages)


def test_module_runs_from_a_clean_interpreter():
    """experiments.py imports it lazily; it must import with nothing but the stdlib."""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import op_secrets",
            str(DEVTOOLS),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
