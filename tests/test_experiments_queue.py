"""Tests for a runner's work queue (`devtools/experiments.py queue`).

The queue joins the open experiment PRs that `gh` lists with the specs on the fetched
`exp/*` branches. These tests pin the state each PR gets, that only PRs carrying
`exp:approved` are offered for launch, and the end-to-end command against a real git
remote with a fake `gh`; none need the network.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "devtools_experiments_queue",
    Path(__file__).resolve().parents[1] / "devtools" / "experiments.py",
)
assert _SPEC is not None and _SPEC.loader is not None
experiments = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = experiments  # dataclasses resolve annotations through sys.modules
_SPEC.loader.exec_module(experiments)

REPO_URL = "https://github.com/leo1oel/small-vlm/pull"


def _spec(exp_id: str, source: str, status: str = "proposed", **extra: str):
    fields = {"id": exp_id, "title": "t", "status": status, "owner": "o", "question": "q?"}
    fields.update(extra)
    text = "---\n" + "".join(f"{k}: {v}\n" for k, v in fields.items()) + "---\n"
    return experiments.parse_spec(f"experiments/{exp_id}/README.md", text, source=source)


def _pr(number: int, branch: str, labels=(), comments=(), created: str = "") -> dict:
    return {
        "url": f"{REPO_URL}/{number}",
        "headRefName": branch,
        "labels": [{"name": name} for name in ("experiment", *labels)],
        "comments": [{"body": body} for body in comments],
        "createdAt": created or f"2026-10-14T00:00:{number:02d}Z",
    }


@pytest.mark.parametrize(
    ("status", "labels", "jobs", "commented", "state"),
    [
        ("proposed", [], False, False, "smoke"),
        ("proposed", [], False, True, "waiting"),
        ("proposed", ["exp:approved"], False, False, "ready"),
        ("approved", ["exp:approved"], False, True, "ready"),
        # Approval withdrawn after a code change: the spec still says approved, the PR does not.
        ("approved", [], False, True, "waiting"),
        ("approved", ["exp:approved"], True, True, "running"),
        ("running", ["exp:running"], True, True, "running"),
        ("results", ["exp:results"], True, True, "results"),
    ],
)
def test_queue_state(status, labels, jobs, commented, state):
    extra = {"jobs": "[{id: 1, arm: a, kind: train}]"} if jobs else {}
    spec = _spec("2026-10-14-x", "origin/exp/x", status=status, **extra)
    assert experiments.queue_state(spec, labels, commented) == state


def test_only_a_marked_comment_from_this_runner_counts():
    pr = _pr(1, "exp/x", comments=["looks good", "🤖 firstmate\n\napproved"])
    assert not experiments.commented_by(pr, "seed")
    pr["comments"].append({"body": "🤖 seed-agent (runner seed)\nsmoke passed"})
    assert experiments.commented_by(pr, "seed")
    assert not experiments.commented_by(pr, "other")


def test_queue_keeps_this_runners_prs_oldest_first_and_matches_by_url_or_branch():
    specs = [
        _spec("2026-10-14-a", "origin/exp/sma-1-2026-10-14-a", runner="seed"),
        _spec("2026-10-14-b", "exp/sma-2-2026-10-14-b", runner="seed"),
        _spec("2026-10-14-c", "origin/exp/sma-3-2026-10-14-c", runner="tillicum"),
        # Its branch was renamed, but the spec records the PR.
        _spec("2026-10-14-d", "origin/exp/old-name", runner="seed", pr=f"{REPO_URL}/4"),
        _spec("2026-10-14-e", "worktree", runner="seed"),
    ]
    prs = [
        _pr(2, "exp/sma-2-2026-10-14-b", labels=["exp:approved"], created="2026-10-14T02:00:00Z"),
        _pr(1, "exp/sma-1-2026-10-14-a", created="2026-10-14T03:00:00Z"),
        _pr(3, "exp/sma-3-2026-10-14-c", labels=["exp:approved"]),
        _pr(4, "exp/sma-4-2026-10-14-d", created="2026-10-14T01:00:00Z"),
        _pr(5, "exp/sma-5-no-spec-pushed-yet"),
    ]
    entries = experiments.queue(specs, prs, "seed")
    assert [(e.spec.id, e.state) for e in entries] == [
        ("2026-10-14-d", "smoke"),
        ("2026-10-14-b", "ready"),
        ("2026-10-14-a", "smoke"),
    ]
    assert experiments.next_pr(entries).spec.id == "2026-10-14-b"
    assert experiments.queue(specs, prs, "nobody") == []


def test_next_offers_a_smoke_only_when_nothing_is_approved_and_never_a_waiting_pr():
    specs = [
        _spec("2026-10-14-a", "origin/exp/a", runner="seed"),
        _spec("2026-10-14-b", "origin/exp/b", runner="seed"),
    ]
    smoked = "🤖 seed-agent (runner seed)\nsmoke passed; ready for approval"
    waiting = experiments.queue(specs, [_pr(1, "exp/a", comments=[smoked])], "seed")
    assert [e.state for e in waiting] == ["waiting"]
    assert experiments.next_pr(waiting) is None
    both = experiments.queue(specs, [_pr(1, "exp/a", comments=[smoked]), _pr(2, "exp/b")], "seed")
    assert experiments.next_pr(both).url == f"{REPO_URL}/2"


def _git(root: Path, *args: str) -> None:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"}
    env |= {"GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, env=env)


def _propose(work: Path, branch: str, exp_id: str, runner: str) -> None:
    _git(work, "checkout", "-q", "-b", branch, "main")
    spec = work / "experiments" / exp_id / "README.md"
    spec.parent.mkdir(parents=True)
    spec.write_text(_spec(exp_id, "worktree", runner=runner).text)
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", f"propose {exp_id}")
    _git(work, "push", "-q", "origin", branch)


def test_queue_command_fetches_the_branches_and_reads_the_prs_from_gh(
    tmp_path, monkeypatch, capsys
):
    origin, work, clone = tmp_path / "origin.git", tmp_path / "work", tmp_path / "clone"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True, capture_output=True)
    (work / "experiments").mkdir()
    (work / "experiments" / "README.md").write_text("# Experiments\n")
    _git(work, "checkout", "-q", "-b", "main")
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", "base")
    _git(work, "push", "-q", "origin", "main")
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True, capture_output=True)
    # Proposed after the runner cloned, so only the queue's fetch brings them in.
    _propose(work, "exp/sma-1-2026-10-14-smoke", "2026-10-14-smoke", "seed")
    _propose(work, "exp/sma-2-2026-10-14-other", "2026-10-14-other", "tillicum")

    prs = [
        _pr(1, "exp/sma-1-2026-10-14-smoke", labels=["exp:approved"]),
        _pr(2, "exp/sma-2-2026-10-14-other", labels=["exp:approved"]),
    ]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(f"#!/bin/sh\ncat <<'EOF'\n{json.dumps(prs)}\nEOF\n")
    (bin_dir / "gh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(experiments, "REPO", clone)

    assert experiments.main(["queue", "--runner", "seed"]) == 0
    out = capsys.readouterr().out
    assert f"{REPO_URL}/1  ready  2026-10-14-smoke" in out
    assert "2026-10-14-other" not in out

    assert experiments.main(["queue", "--runner", "seed", "--next", "--no-fetch"]) == 0
    assert capsys.readouterr().out == f"ready {REPO_URL}/1\n"
    assert experiments.main(["queue", "--runner", "tillicum", "--next", "--no-fetch"]) == 0
    assert capsys.readouterr().out == f"ready {REPO_URL}/2\n"
    assert experiments.main(["queue", "--runner", "nobody", "--next", "--no-fetch"]) == 1
