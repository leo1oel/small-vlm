"""Tests for the experiment registry (devtools/experiments.py).

The first test is the repository check: every committed spec under experiments/
is valid and the generated registry table in experiments/README.md is current.
The rest pin validation, Slurm-driven status edges, and branch discovery on
throwaway trees; none of them need Slurm, a GPU, or the network.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "devtools_experiments", Path(__file__).resolve().parents[1] / "devtools" / "experiments.py"
)
assert _SPEC is not None and _SPEC.loader is not None
experiments = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = experiments  # dataclasses resolve annotations through sys.modules
_SPEC.loader.exec_module(experiments)

README = """# Experiments

<!-- registry:start -->
<!-- registry:end -->
"""


def _spec_text(exp_id: str, status: str = "proposed", **extra: str) -> str:
    fields = {
        "id": exp_id,
        "title": "A test experiment",
        "status": status,
        "owner": "test",
        "question": "Does the test pass?",
        **extra,
    }
    body = "\n".join(f"{k}: {v}" for k, v in fields.items())
    return f"---\n{body}\n---\n\n# A test experiment\n"


def _tree(tmp_path: Path, specs: dict[str, str]) -> Path:
    root = tmp_path / "repo"
    (root / "experiments").mkdir(parents=True)
    (root / "experiments" / "README.md").write_text(README)
    for exp_id, text in specs.items():
        (root / "experiments" / exp_id).mkdir()
        (root / "experiments" / exp_id / "README.md").write_text(text)
    return root


def test_repository_experiments_are_valid_and_registry_is_current():
    assert experiments.check() == []


def test_template_creates_a_valid_proposed_spec(tmp_path):
    root = _tree(tmp_path, {})
    template = Path(experiments.REPO, "experiments", "TEMPLATE.md").read_text()
    (root / "experiments" / "TEMPLATE.md").write_text(template)
    path = experiments.new("my-run", "2026-10-11", root)
    spec = experiments.parse_spec(str(path.relative_to(root)), path.read_text())
    assert spec.id == "2026-10-11-my-run"
    assert spec.meta["branch"] == "exp/2026-10-11-my-run"
    assert experiments.validate(spec) == []
    with pytest.raises(FileExistsError):
        experiments.new("my-run", "2026-10-11", root)
    with pytest.raises(ValueError):
        experiments.new("Bad_Slug", "2026-10-11", root)


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (_spec_text("2026-10-11-a", status="paused"), "status 'paused'"),
        (_spec_text("2026-10-11-other"), "does not match its directory"),
        (_spec_text("2026-10-11-a", status="running"), "needs commit"),
        (_spec_text("2026-10-11-a", status="running", commit="abc1234"), "needs the Slurm jobs"),
        (
            _spec_text("2026-10-11-a", status="results", commit="abc1234", jobs="[{id: 1}]"),
            "needs a one-line result",
        ),
        (_spec_text("2026-10-11-a", pr="PR 12"), "full https:// URL"),
        (_spec_text("2026-10-11-a", jobs="[123]"), "mappings with an id"),
        ("# no front matter\n", "missing YAML front matter"),
    ],
)
def test_check_reports_invalid_specs(tmp_path, text, problem):
    root = _tree(tmp_path, {"2026-10-11-a": text})
    assert any(problem in p for p in experiments.check(root))


def test_check_flags_a_stale_registry_table(tmp_path):
    root = _tree(tmp_path, {"2026-10-11-a": _spec_text("2026-10-11-a")})
    assert any("registry table is stale" in p for p in experiments.check(root))
    assert experiments.render(root)
    assert experiments.check(root) == []
    assert not experiments.render(root)


def test_table_lists_active_work_first_then_newest():
    def spec(exp_id, status):
        return experiments.parse_spec(
            f"experiments/{exp_id}/README.md", _spec_text(exp_id, status=status)
        )

    table = experiments.render_table(
        [
            spec("2026-10-01-old", "done"),
            spec("2026-10-03-new", "done"),
            spec("2026-10-02-live", "running"),
        ]
    )
    order = [line.split("](")[0].removeprefix("| [") for line in table.splitlines()[2:]]
    assert order == ["2026-10-02-live", "2026-10-03-new", "2026-10-01-old"]


def test_sync_applies_only_the_slurm_driven_edges(tmp_path):
    jobs = "[{id: 11}, {id: 12}]"
    root = _tree(
        tmp_path,
        {
            "2026-10-11-approved": _spec_text(
                "2026-10-11-approved", status="approved", commit="abc1234", jobs=jobs
            ),
            "2026-10-11-running": _spec_text(
                "2026-10-11-running", status="running", commit="abc1234", jobs=jobs
            ),
            "2026-10-11-partial": _spec_text(
                "2026-10-11-partial",
                status="running",
                commit="abc1234",
                jobs="[{id: 11}, {id: 13}]",
            ),
            "2026-10-11-proposed": _spec_text("2026-10-11-proposed", jobs=jobs),
        },
    )
    states = {11: "COMPLETED", 12: "COMPLETED", 13: "FAILED"}
    changes = experiments.sync(root, sacct=lambda ids: {i: states[i] for i in ids if i in states})
    assert sorted(changes) == [
        "2026-10-11-approved: approved -> running",
        "2026-10-11-running: running -> results",
    ]
    statuses = {s.id: s.status for s in experiments.worktree_specs(root)}
    assert statuses == {
        "2026-10-11-approved": "running",
        "2026-10-11-running": "results",
        "2026-10-11-partial": "running",
        "2026-10-11-proposed": "proposed",
    }
    # The spec body and other front matter survive the status rewrite.
    text = (root / "experiments" / "2026-10-11-running" / "README.md").read_text()
    assert text == _spec_text("2026-10-11-running", status="results", commit="abc1234", jobs=jobs)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_list_includes_specs_from_unmerged_exp_branches(tmp_path):
    root = _tree(
        tmp_path,
        {"2026-10-11-main": _spec_text("2026-10-11-main", status="done", commit="unrecorded")},
    )
    _git(root, "init", "-q", "-b", "main")
    _git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "base",
    )
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "main spec")
    _git(root, "checkout", "-q", "-b", "exp/2026-10-12-branch")
    branch_dir = root / "experiments" / "2026-10-12-branch"
    branch_dir.mkdir()
    (branch_dir / "README.md").write_text(_spec_text("2026-10-12-branch"))
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "propose")
    _git(root, "checkout", "-q", "main")
    # Branches linked to a Linear issue carry its identifier: exp/sma-12-<id>.
    _git(root, "checkout", "-q", "-b", "exp/sma-12-2026-10-13-linked")
    linked_dir = root / "experiments" / "2026-10-13-linked"
    linked_dir.mkdir()
    (linked_dir / "README.md").write_text(
        _spec_text("2026-10-13-linked", linear="SMA-12", branch="exp/sma-12-2026-10-13-linked")
    )
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "propose")
    _git(root, "checkout", "-q", "main")

    found = {s.id: s.source for s in experiments.all_specs(root)}
    assert found == {
        "2026-10-11-main": "worktree",
        "2026-10-12-branch": "exp/2026-10-12-branch",
        "2026-10-13-linked": "exp/sma-12-2026-10-13-linked",
    }

    _git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "merge",
        "exp/2026-10-12-branch",
    )
    found = {s.id: s.source for s in experiments.all_specs(root)}
    assert found == {
        "2026-10-11-main": "worktree",
        "2026-10-12-branch": "worktree",
        "2026-10-13-linked": "exp/sma-12-2026-10-13-linked",
    }
