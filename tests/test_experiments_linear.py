"""Tests for the Linear side of the experiment workflow (devtools/linear_api.py, experiments.py).

Every Linear request goes through a fake `urlopen` that plays a tiny in-memory Linear
GraphQL server, so these tests pin the requests the tooling sends (marker, no Approved,
idempotent comments) without the network or an API key.
"""

import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

_DEVTOOLS = Path(__file__).resolve().parents[1] / "devtools"
_SPEC = importlib.util.spec_from_file_location("devtools_experiments", _DEVTOOLS / "experiments.py")
assert _SPEC is not None and _SPEC.loader is not None
experiments = sys.modules.get(_SPEC.name) or importlib.util.module_from_spec(_SPEC)
if _SPEC.name not in sys.modules:
    sys.modules[_SPEC.name] = experiments  # dataclasses resolve annotations through sys.modules
    _SPEC.loader.exec_module(experiments)
linear_api = sys.modules["linear_api"]

KEY = "lin_api_secret_test_key"
STATES = {
    "Backlog": "backlog",
    "Todo": "unstarted",
    "Approved": "unstarted",
    "Running": "started",
    "In Review": "started",
    "Done": "completed",
    "Canceled": "canceled",
}
README = "# Experiments\n\n<!-- registry:start -->\n<!-- registry:end -->\n"
PR = "https://github.com/leo1oel/small-vlm/pull/7"


class FakeLinear:
    """In-memory stand-in for api.linear.app/graphql, called as urllib's urlopen."""

    def __init__(self) -> None:
        self.issues: dict[str, dict[str, Any]] = {}
        self.labels = {"l-experiment": "experiment", "l-runner-tillicum": "runner:tillicum"}
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.fail: Exception | None = None
        self.uploads: list[tuple[str, bytes, dict[str, str]]] = []
        self.views: list[tuple[str, str]] = []
        self.view_filters: list[dict[str, Any]] = []

    def add(self, number: int, state: str = "Todo", **extra: Any) -> dict[str, Any]:
        issue = {
            "id": f"uuid-{number}",
            "identifier": f"SMA-{number}",
            "url": f"https://linear.app/leonardo6/issue/SMA-{number}",
            "title": extra.pop("title", f"issue {number}"),
            "description": extra.pop("description", ""),
            "state": state,
            "labels": extra.pop("labels", []),
            "comments": [],
        }
        self.issues[issue["identifier"]] = issue
        return issue

    def _find(self, ref: str) -> dict[str, Any] | None:
        return next((i for i in self.issues.values() if ref in (i["id"], i["identifier"])), None)

    @staticmethod
    def _node(issue: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": issue["id"],
            "identifier": issue["identifier"],
            "url": issue["url"],
            "title": issue["title"],
            "description": issue["description"],
            "state": {"name": issue["state"], "type": STATES[issue["state"]]},
            "labels": {"nodes": [{"name": name} for name in issue["labels"]]},
        }

    def __call__(self, request: Any, timeout: float) -> io.BytesIO:
        if self.fail is not None:
            raise self.fail
        if request.get_method() == "PUT":  # the signed upload of a file
            self.uploads.append((request.full_url, request.data, dict(request.header_items())))
            return io.BytesIO(b"")
        self.headers.append(dict(request.header_items()))
        body = json.loads(request.data)
        self.requests.append(body)
        query, var = body["query"], body["variables"]
        if "teams(" in query:
            data: dict[str, Any] = {
                "teams": {
                    "nodes": [
                        {
                            "id": "team-1",
                            "states": {"nodes": [{"id": f"s-{n}", "name": n} for n in STATES]},
                            "labels": {
                                "nodes": [{"id": i, "name": n} for i, n in self.labels.items()]
                            },
                        }
                    ]
                }
            }
        elif "issueCreate" in query:
            spec = var["input"]
            issue = self.add(
                len(self.issues) + 100,
                state=spec["stateId"].removeprefix("s-"),
                title=spec["title"],
                description=spec["description"],
                labels=["experiment"] if spec["labelIds"] == ["l-experiment"] else [],
            )
            data = {"issueCreate": {"issue": self._node(issue)}}
        elif "issueUpdate" in query:
            issue = self._find(var["id"])
            assert issue is not None
            if "state" in var:
                issue["state"] = var["state"].removeprefix("s-")
            else:
                issue.update(var["input"])
            data = {"issueUpdate": {"success": True}}
        elif "issueLabelCreate" in query:
            spec = var["input"]
            assert spec["teamId"] == "team-1" and spec["name"] not in self.labels.values()
            label_id = f"l-{spec['name'].replace(':', '-')}"
            self.labels[label_id] = spec["name"]
            data = {"issueLabelCreate": {"issueLabel": {"id": label_id, "name": spec["name"]}}}
        elif "customViews(" in query:
            nodes = [{"name": n, "slugId": v, "team": {"id": "team-1"}} for n, v in self.views]
            data = {"customViews": {"nodes": nodes}}
        elif "customViewCreate" in query:
            spec = var["input"]
            assert spec["teamId"] == "team-1" and spec["shared"] is True
            self.views.append((spec["name"], f"view-{len(self.views)}"))
            self.view_filters.append(spec["filterData"])
            data = {"customViewCreate": {"customView": {"slugId": self.views[-1][1]}}}
        elif "issueRemoveLabel" in query:
            issue = self._find(var["id"])
            assert issue is not None
            issue["labels"].remove(self.labels[var["label"]])
            data = {"issueRemoveLabel": {"success": True}}
        elif "issueAddLabel" in query:
            issue = self._find(var["id"])
            assert issue is not None
            issue["labels"].append(self.labels[var["label"]])
            data = {"issueAddLabel": {"success": True}}
        elif "fileUpload" in query:
            n = len(self.mutations("fileUpload"))
            data = {
                "fileUpload": {
                    "success": True,
                    "uploadFile": {
                        "uploadUrl": f"https://storage.example/put/{n}",
                        "assetUrl": f"https://uploads.linear.app/asset-{n}?sig={n}",
                        "headers": [{"key": "x-goog-meta", "value": "1"}],
                    },
                }
            }
        elif "commentCreate" in query:
            issue = self._find(var["input"]["issueId"])
            assert issue is not None
            issue["comments"].append(var["input"]["body"])
            data = {"commentCreate": {"success": True}}
        elif "comments(" in query:
            issue = self._find(var["id"])
            assert issue is not None
            nodes = [{"body": b} for b in issue["comments"]]
            data = {"issue": {"comments": {"nodes": nodes}}}
        elif "issue(id" in query:
            issue = self._find(var["id"])
            data = {"issue": self._node(issue) if issue else None}
        else:
            raise AssertionError(f"unexpected query: {query}")
        return io.BytesIO(json.dumps({"data": data}).encode())

    def mutations(self, name: str) -> list[dict[str, Any]]:
        return [r["variables"] for r in self.requests if name in r["query"]]


@pytest.fixture
def server() -> FakeLinear:
    return FakeLinear()


@pytest.fixture
def client(server: FakeLinear) -> Any:
    return linear_api.Linear(KEY, urlopen=server)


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


def _meta(root: Path, exp_id: str) -> dict[str, Any]:
    path = root / "experiments" / exp_id / "README.md"
    return experiments.parse_spec(f"experiments/{exp_id}/README.md", path.read_text()).meta


def _no_slurm(ids: list[int]) -> dict[int, str]:
    return {}


# --- the client ---------------------------------------------------------------------------


def test_client_sends_the_key_only_in_the_authorization_header(client, server):
    server.add(1)
    assert client.issue("SMA-1").state == "Todo"
    assert server.headers[0]["Authorization"] == KEY
    assert KEY not in json.dumps(server.requests)
    assert KEY not in repr(client)


def test_client_marks_every_description_and_comment(client, server):
    issue = client.create_issue("t", "plain description", "Backlog")
    client.comment(issue, "plain comment")
    client.comment(issue, f"{linear_api.MARKER}\n\nalready marked")
    stored = server.issues[issue.identifier]
    assert stored["description"] == f"{linear_api.MARKER}\n\nplain description"
    assert stored["labels"] == ["experiment"]
    assert stored["comments"] == [
        f"{linear_api.MARKER}\n\nplain comment",
        f"{linear_api.MARKER}\n\nalready marked",
    ]


def test_client_never_moves_or_creates_an_issue_into_approved(client, server):
    server.add(1)
    issue = client.issue("SMA-1")
    with pytest.raises(linear_api.LinearError, match="only the captain"):
        client.set_state(issue, "Approved")
    with pytest.raises(linear_api.LinearError, match="only the captain"):
        client.create_issue("t", "d", "Approved")
    assert server.mutations("issueUpdate") == []
    assert server.mutations("issueCreate") == []
    assert server.issues["SMA-1"]["state"] == "Todo"


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.HTTPError("https://api.linear.app/graphql", 401, "nope", {}, None),  # type: ignore[arg-type]
        urllib.error.URLError("no route to host"),
        TimeoutError("timed out"),
    ],
)
def test_client_turns_transport_failures_into_linear_errors(client, server, failure):
    server.fail = failure
    with pytest.raises(linear_api.LinearError) as raised:
        client.issue("SMA-1")
    assert KEY not in str(raised.value)


def test_from_env_skips_linear_quietly_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("LINEAR_API_KEY", raising=False)
    monkeypatch.setattr(linear_api, "KEY_FILE", tmp_path / "missing")
    warnings: list[str] = []
    assert linear_api.Linear.from_env(warnings.append) is None
    assert len(warnings) == 1 and "skipping Linear" in warnings[0]

    (tmp_path / "key").write_text(f"{KEY}\n")
    monkeypatch.setattr(linear_api, "KEY_FILE", tmp_path / "key")
    assert linear_api.Linear.from_env(warnings.append) is not None
    monkeypatch.setenv("LINEAR_API_KEY", "from-env")
    assert linear_api.read_key() == "from-env"


# --- sync ---------------------------------------------------------------------------------


def test_sync_reads_linear_approval_and_records_the_pr_head(tmp_path, client, server):
    server.add(1, state="Approved", labels=["experiment"])
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _spec_text(exp_id, pr=PR, linear="SMA-1", commit="")})
    head = "9ed802854f74d22bac1e92c3588f8417d4105b21"

    changes = experiments.sync(
        root,
        sacct=_no_slurm,
        linear=client,
        github=lambda url: {"labels": ["experiment", "exp:proposed"], "head": head},
    )

    assert changes == [
        f"{exp_id}: proposed -> approved (SMA-1 Approved in Linear)",
        f"{exp_id}: commit {head} (approved PR head)",
    ]
    meta = _meta(root, exp_id)
    assert meta["status"] == "approved" and meta["commit"] == head
    # Approval belongs to the captain: the issue stays where they put it, with no comment.
    assert server.issues["SMA-1"]["state"] == "Approved"
    assert server.mutations("issueUpdate") == [] and server.mutations("commentCreate") == []


def test_sync_waits_for_the_pr_when_the_plan_is_approved_first(tmp_path, client, server, capsys):
    server.add(1, state="Approved")
    exp_id = "2026-10-11-a"
    path = tmp_path / "repo" / "experiments" / exp_id / "README.md"
    root = _tree(tmp_path, {exp_id: _spec_text(exp_id, linear="SMA-1", commit="")})
    head = "a" * 40
    github = lambda url: {"labels": [], "head": head}  # noqa: E731

    assert experiments.sync(root, sacct=_no_slurm, linear=client, github=github) == []
    assert "open the PR" in capsys.readouterr().err
    assert _meta(root, exp_id)["status"] == "proposed"

    path.write_text(experiments.set_field(path.read_text(), "pr", PR))
    experiments.sync(root, sacct=_no_slurm, linear=client, github=github)
    assert _meta(root, exp_id)["status"] == "approved" and _meta(root, exp_id)["commit"] == head


def test_sync_reads_the_github_approval_label_without_linear(tmp_path):
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _spec_text(exp_id, pr=PR, commit="abc1234")})
    changes = experiments.sync(
        root, sacct=_no_slurm, github=lambda url: {"labels": ["exp:approved"], "head": "f" * 40}
    )
    assert changes == [f"{exp_id}: proposed -> approved (PR label exp:approved)"]
    assert _meta(root, exp_id)["commit"] == "abc1234"  # an existing commit is kept


def test_sync_leaves_an_unapproved_proposal_alone(tmp_path, client, server):
    server.add(1, state="Todo")
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _spec_text(exp_id, pr=PR, linear="SMA-1")})
    experiments.sync(
        root, sacct=_no_slurm, linear=client, github=lambda url: {"labels": [], "head": "f" * 40}
    )
    assert _meta(root, exp_id)["status"] == "proposed"
    # The proposal comment is posted once, linking the spec and the PR.
    (comment,) = server.issues["SMA-1"]["comments"]
    assert comment.startswith(linear_api.MARKER) and PR in comment and "Approved" in comment
    experiments.sync(root, sacct=_no_slurm, linear=client)
    assert len(server.issues["SMA-1"]["comments"]) == 1


def test_sync_mirrors_each_stage_to_linear_with_one_comment_each(tmp_path, client, server):
    server.add(1, state="Approved", labels=["experiment"])
    exp_id = "2026-10-11-a"
    path = tmp_path / "repo" / "experiments" / exp_id / "README.md"
    root = _tree(
        tmp_path,
        {
            exp_id: _spec_text(
                exp_id,
                status="approved",
                pr=PR,
                linear="SMA-1",
                branch=f"exp/sma-1-{exp_id}",
                commit="abc1234",
                jobs="[{id: 11}, {id: 12}]",
            )
        },
    )
    states = {11: "RUNNING", 12: "PENDING"}
    sacct = lambda ids: {i: states[i] for i in ids if i in states}  # noqa: E731

    changes = experiments.sync(root, sacct=sacct, linear=client)
    assert changes == [
        f"{exp_id}: approved -> running",
        "SMA-1: Approved -> Running",
        "SMA-1: commented running",
    ]
    assert "11, 12" in server.issues["SMA-1"]["comments"][-1]
    assert experiments.sync(root, sacct=sacct, linear=client) == []  # idempotent

    states.update({11: "COMPLETED", 12: "COMPLETED"})
    changes = experiments.sync(root, sacct=sacct, linear=client)
    assert changes == [
        f"{exp_id}: running -> results",
        "SMA-1: Running -> In Review",
        "SMA-1: commented jobs finished",
    ]

    path.write_text(experiments.set_field(path.read_text(), "result", "Yes, by 3 points."))
    assert experiments.sync(root, sacct=sacct, linear=client) == ["SMA-1: commented results"]
    assert "Yes, by 3 points." in server.issues["SMA-1"]["comments"][-1]

    path.write_text(experiments.set_status(path.read_text(), "done"))
    changes = experiments.sync(root, sacct=sacct, linear=client)
    assert changes == ["SMA-1: In Review -> Done", "SMA-1: commented done"]
    assert "/blob/main/experiments/" in server.issues["SMA-1"]["comments"][-1]
    assert all(c.startswith(linear_api.MARKER) for c in server.issues["SMA-1"]["comments"])
    assert not any(v["state"] == "s-Approved" for v in server.mutations("issueUpdate"))


def test_sync_does_not_reopen_an_issue_the_captain_closed(tmp_path, client, server, capsys):
    server.add(1, state="Canceled")
    exp_id = "2026-10-11-a"
    root = _tree(
        tmp_path,
        {
            exp_id: _spec_text(
                exp_id, status="running", linear="SMA-1", commit="abc1234", jobs="[{id: 11}]"
            )
        },
    )
    assert experiments.sync(root, sacct=lambda ids: {11: "RUNNING"}, linear=client) == []
    assert server.issues["SMA-1"]["state"] == "Canceled"
    assert server.issues["SMA-1"]["comments"] == []
    assert "Canceled in Linear" in capsys.readouterr().err


def test_sync_keeps_working_when_linear_is_unreachable(tmp_path, client, server, capsys):
    server.add(1, state="Approved")
    server.fail = urllib.error.URLError("offline")
    exp_id = "2026-10-11-a"
    root = _tree(
        tmp_path,
        {
            exp_id: _spec_text(
                exp_id, status="approved", linear="SMA-1", commit="abc1234", jobs="[{id: 11}]"
            )
        },
    )
    changes = experiments.sync(root, sacct=lambda ids: {11: "RUNNING"}, linear=client)
    assert changes == [f"{exp_id}: approved -> running"]
    assert "skipping Linear" in capsys.readouterr().err


# --- new, link, validation, registry ------------------------------------------------------


def test_new_with_create_links_a_fresh_todo_issue(tmp_path, client, server):
    root = _tree(tmp_path, {})
    template = Path(experiments.REPO, "experiments", "TEMPLATE.md").read_text()
    (root / "experiments" / "TEMPLATE.md").write_text(template)
    path = experiments.new("my-run", "2026-10-11", root, title="My run")
    spec = experiments.parse_spec(str(path.relative_to(root)), path.read_text())

    issue = experiments.link(spec, client, root, title="My run")

    stored = server.issues[issue.identifier]
    assert stored["state"] == "Todo" and stored["labels"] == ["experiment"]
    assert stored["title"] == "My run"
    assert stored["description"].startswith(linear_api.MARKER)
    assert "experiments/2026-10-11-my-run/README.md" in stored["description"]
    linked = experiments.parse_spec(spec.path, path.read_text())
    assert linked.meta["linear"] == issue.identifier
    assert linked.meta["title"] == "My run"
    assert linked.meta["branch"] == f"exp/{issue.identifier.lower()}-2026-10-11-my-run"
    assert experiments.validate(linked) == []


def test_link_names_the_branch_after_a_captain_request(tmp_path, client, server):
    server.add(12, state="Todo", title="Try a bigger batch")
    exp_id = "2026-10-11-batch"
    root = _tree(tmp_path, {exp_id: _spec_text(exp_id, branch=f"exp/{exp_id}")})
    spec = experiments.worktree_specs(root)[0]

    experiments.link(spec, client, root, identifier="SMA-12")

    meta = _meta(root, exp_id)
    assert meta["linear"] == "SMA-12" and meta["branch"] == f"exp/sma-12-{exp_id}"
    stored = server.issues["SMA-12"]
    assert stored["labels"] == ["experiment"] and stored["state"] == "Todo"
    assert stored["comments"] == []  # questions and plans are the agent's own comments


CAPTAIN_TEXT = "try bigger batch?\n\n## maybe\n\n- 2x lr too"


def test_adopt_keeps_the_original_request_verbatim(client, server, capsys):
    server.add(12, state="Todo", title="bigger batch", description=CAPTAIN_TEXT)

    experiments.adopt(client, "SMA-12", title="Stage-2 caption: batch 512 vs 256 at 2x LR")

    stored = server.issues["SMA-12"]
    assert stored["title"] == "Stage-2 caption: batch 512 vs 256 at 2x LR"
    assert stored["labels"] == ["experiment"]
    description = stored["description"]
    assert description.startswith(f"{linear_api.MARKER}\n\n## Original request\n\n")
    assert f"**Title:** bigger batch\n\n{CAPTAIN_TEXT}\n\n## Plan\n\n" in description
    assert experiments.PLAN_PLACEHOLDER in description
    assert capsys.readouterr().err == ""

    # Adopting again with a plan keeps the original words and replaces only the plan.
    experiments.adopt(client, "SMA-12", plan="1. Run both arms for 2k steps.\n")
    description = stored["description"]
    assert f"**Title:** bigger batch\n\n{CAPTAIN_TEXT}\n\n## Plan\n\n1. Run both" in description
    assert experiments.PLAN_PLACEHOLDER not in description
    assert stored["title"] == "Stage-2 caption: batch 512 vs 256 at 2x LR"
    updates = len(server.mutations("issueUpdate"))
    experiments.adopt(client, "SMA-12")
    assert len(server.mutations("issueUpdate")) == updates  # nothing changed, nothing sent


def test_adopt_warns_about_backlog_and_refuses_agent_issues(client, server, capsys):
    server.add(12, state="Backlog", title="later")
    experiments.adopt(client, "SMA-12")
    assert "do not act yet" in capsys.readouterr().err
    server.add(13, description=f"{linear_api.MARKER}\n\nExperiment `x`: ...")
    with pytest.raises(linear_api.LinearError, match="written by an agent"):
        experiments.adopt(client, "SMA-13")


def test_new_from_linear_prefills_the_spec_with_the_request(tmp_path, client, server, monkeypatch):
    server.add(12, state="Todo", title="bigger batch", description=CAPTAIN_TEXT)
    root = _tree(tmp_path, {})
    template = Path(experiments.REPO, "experiments", "TEMPLATE.md").read_text()
    (root / "experiments" / "TEMPLATE.md").write_text(template)
    monkeypatch.setattr(experiments, "REPO", root)
    monkeypatch.setattr(experiments.Linear, "from_env", classmethod(lambda cls, warn: client))

    args = ["new", "batch", "--date", "2026-10-11", "--from-linear", "SMA-12"]
    assert experiments.main([*args, "--title", "Batch 512 vs 256"]) == 0

    path = root / "experiments" / "2026-10-11-batch" / "README.md"
    spec = experiments.parse_spec("experiments/2026-10-11-batch/README.md", path.read_text())
    assert spec.meta["title"] == "Batch 512 vs 256" == server.issues["SMA-12"]["title"]
    assert spec.meta["linear"] == "SMA-12"
    assert spec.meta["branch"] == "exp/sma-12-2026-10-11-batch"
    assert "Requested in [SMA-12](" in spec.text
    assert "> try bigger batch?\n>\n> ## maybe\n>\n> - 2x lr too\n" in spec.text
    assert experiments.validate(spec) == []


def test_comment_command_marks_the_text(client, server, monkeypatch):
    server.add(12)
    monkeypatch.setattr(experiments.Linear, "from_env", classmethod(lambda cls, warn: client))
    assert experiments.main(["comment", "SMA-12", "--body", "Two questions: ..."]) == 0
    assert server.issues["SMA-12"]["comments"] == [f"{linear_api.MARKER}\n\nTwo questions: ..."]


def test_backfill_creates_a_done_issue_without_a_redundant_comment(tmp_path, client, server):
    exp_id = "2026-10-06-old"
    text = _spec_text(exp_id, status="done", commit="unrecorded", jobs="[{id: 1}]")
    root = _tree(tmp_path, {exp_id: text.replace("owner:", "result: It worked.\nowner:")})
    spec = experiments.worktree_specs(root)[0]

    issue = experiments.link(spec, client, root)

    stored = server.issues[issue.identifier]
    assert stored["state"] == "Done"
    assert "It worked." in stored["description"] and "/blob/main/" in stored["description"]
    assert _meta(root, exp_id)["linear"] == issue.identifier
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == []
    assert stored["comments"] == []


@pytest.mark.parametrize(
    ("extra", "problem"),
    [
        ({"linear": "sma-12"}, "not a Linear identifier"),
        ({"linear": "SMA-12", "branch": "exp/2026-10-11-a"}, "must contain sma-12"),
    ],
)
def test_validate_checks_the_linear_fields(extra, problem):
    spec = experiments.parse_spec(
        "experiments/2026-10-11-a/README.md", _spec_text("2026-10-11-a", **extra)
    )
    assert any(problem in e for e in experiments.validate(spec))


def test_registry_table_links_the_linear_issue():
    spec = experiments.parse_spec(
        "experiments/2026-10-11-a/README.md", _spec_text("2026-10-11-a", linear="SMA-12")
    )
    table = experiments.render_table([spec])
    assert "| [SMA-12](https://linear.app/leonardo6/issue/SMA-12) |" in table


# --- runners ------------------------------------------------------------------------------

HEAD = "9ed802854f74d22bac1e92c3588f8417d4105b21"


def _pr(*labels: str) -> Any:
    return lambda url: {"labels": list(labels), "head": HEAD}


def test_issue_runner_reads_the_one_runner_label(client, server):
    server.add(1, labels=["experiment"])
    server.add(2, labels=["experiment", "runner:delta"])
    server.add(3, labels=["runner:delta", "runner:tillicum"])
    assert linear_api.issue_runner(client.issue("SMA-1")) is None
    assert linear_api.issue_runner(client.issue("SMA-2")) == "delta"
    with pytest.raises(linear_api.LinearError, match="several runner labels"):
        linear_api.issue_runner(client.issue("SMA-3"))


def test_set_runner_creates_a_missing_label_once_and_never_relabels(client, server):
    server.add(1)
    server.add(2)
    server.add(3, labels=["runner:tillicum"])
    client.set_runner(client.issue("SMA-1"), "delta")
    client.set_runner(client.issue("SMA-2"), "delta")
    client.set_runner(client.issue("SMA-3"), "tillicum")  # already labeled: nothing sent
    assert server.issues["SMA-1"]["labels"] == ["runner:delta"]
    assert server.issues["SMA-2"]["labels"] == ["runner:delta"]
    assert len(server.mutations("issueLabelCreate")) == 1
    assert len(server.mutations("issueAddLabel")) == 2
    with pytest.raises(linear_api.LinearError, match="already belongs to runner:tillicum"):
        client.set_runner(client.issue("SMA-3"), "delta")
    assert server.issues["SMA-3"]["labels"] == ["runner:tillicum"]


def test_sync_labels_an_unlabeled_issue_with_the_specs_runner(tmp_path, client, server):
    server.add(1, state="Todo")  # no label would mean tillicum, which acts on Approved issues
    server.add(2, state="Todo")
    root = _tree(
        tmp_path,
        {
            "2026-10-11-a": _spec_text("2026-10-11-a", linear="SMA-1", runner="delta"),
            "2026-10-11-b": _spec_text("2026-10-11-b", linear="SMA-2"),
        },
    )
    changes = experiments.sync(root, sacct=_no_slurm, linear=client, runner="tillicum")
    assert changes == ["SMA-1: labeled runner:delta"]
    assert server.issues["SMA-1"]["labels"] == ["runner:delta"]
    assert server.issues["SMA-2"]["labels"] == []  # tillicum needs no label


def test_approval_never_starts_a_spec_another_runner_owns(tmp_path, client, server, capsys):
    """The captain labeled the issue for delta; tillicum's sync must not record approval
    or apply its own Slurm states to that spec, even though the spec still says tillicum."""
    server.add(1, state="Approved", labels=["experiment", "runner:delta"])
    exp_id = "2026-10-11-a"
    text = _spec_text(exp_id, pr=PR, linear="SMA-1", runner="tillicum", jobs="[{id: 11}]")
    root = _tree(tmp_path, {exp_id: text})

    changes = experiments.sync(
        root,
        sacct=lambda ids: {11: "RUNNING"},
        linear=client,
        github=_pr("experiment", "exp:approved"),
        runner="tillicum",
    )

    assert changes == []
    assert (root / "experiments" / exp_id / "README.md").read_text() == text
    assert server.issues["SMA-1"]["state"] == "Approved"
    assert server.issues["SMA-1"]["comments"] == []
    assert "only delta launches it" in capsys.readouterr().err


def test_sync_takes_the_captains_label_for_its_own_spec(tmp_path, client, server):
    server.add(1, state="Todo", labels=["runner:tillicum"])
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _spec_text(exp_id, linear="SMA-1")})
    changes = experiments.sync(root, sacct=_no_slurm, linear=client, runner="tillicum")
    assert changes == [f"{exp_id}: runner tillicum (Linear label)"]
    assert _meta(root, exp_id)["runner"] == "tillicum"


def _branch_spec(exp_id: str, **extra: str) -> Any:
    path = f"experiments/{exp_id}/README.md"
    return experiments.parse_spec(path, _spec_text(exp_id, **extra), source=f"origin/exp/{exp_id}")


def test_sync_mirrors_another_runners_branch_spec_to_linear(tmp_path, client, server, monkeypatch):
    server.add(2, state="Approved", labels=["experiment", "runner:delta"])
    server.add(3, state="Approved", labels=["experiment", "runner:delta"])
    running = _branch_spec(
        "2026-10-11-run",
        status="running",
        runner="delta",
        cluster="delta",
        linear="SMA-2",
        pr=PR,
        branch="exp/sma-2-2026-10-11-run",
        commit="abc1234",
        jobs="[{id: 7001}, {id: node3-a}]",
    )
    waiting = _branch_spec(
        "2026-10-11-wait", runner="delta", linear="SMA-3", pr=PR.replace("7", "8")
    )
    monkeypatch.setattr(experiments, "branch_specs", lambda root: [running, waiting])
    root = _tree(tmp_path, {})
    marked_prs: list[tuple[str, str]] = []
    looked_up: list[list[int]] = []

    def sacct(ids: list[int]) -> dict[int, str]:
        looked_up.append(ids)
        return {7001: "COMPLETED"}  # a Tillicum job that happens to share the id

    changes = experiments.sync(
        root,
        sacct=sacct,
        linear=client,
        github=_pr("experiment", "exp:proposed"),
        mark_approved=lambda url, comment: marked_prs.append((url, comment)),
        runner="tillicum",
        branches=True,
    )

    assert looked_up == [[]]  # another cluster's job ids are never looked up here
    assert changes == [
        "SMA-2: Approved -> Running",
        "SMA-2: commented running",
        "2026-10-11-wait: labeled the PR exp:approved (SMA-3 Approved)",
    ]
    comment = server.issues["SMA-2"]["comments"][0]
    assert comment.startswith(linear_api.MARKER)
    assert "on delta (7001, node3-a)" in comment and "/blob/exp/sma-2-" in comment
    # The proposal waits for its runner to record the approval; its issue stays Approved.
    assert server.issues["SMA-3"]["state"] == "Approved"
    assert server.issues["SMA-3"]["comments"] == []
    ((url, approval),) = marked_prs
    assert url == PR.replace("7", "8")
    assert approval.startswith(linear_api.MARKER) and HEAD in approval and "SMA-3" in approval
    # Once the label is on the PR, sync does not copy it again.
    experiments.sync(
        root,
        sacct=sacct,
        linear=client,
        github=_pr("exp:approved"),
        mark_approved=lambda url, comment: marked_prs.append((url, comment)),
        runner="tillicum",
        branches=True,
    )
    assert len(marked_prs) == 1


def test_an_external_runner_syncs_through_github_alone(tmp_path, monkeypatch):
    """A runner without Linear reads the copied exp:approved label and its own Slurm
    states, and leaves the captain's agent's specs to it."""
    monkeypatch.setenv("VLM_RUNNER", "delta")
    monkeypatch.delenv("LINEAR_API_KEY", raising=False)
    root = _tree(
        tmp_path,
        {
            "2026-10-11-mine": _spec_text("2026-10-11-mine", pr=PR, runner="delta"),
            "2026-10-11-live": _spec_text(
                "2026-10-11-live",
                status="running",
                runner="delta",
                cluster="delta",
                commit="abc1234",
                jobs="[{id: 21}]",
            ),
            "2026-10-11-theirs": _spec_text(
                "2026-10-11-theirs", status="approved", commit="abc1234", jobs="[{id: 22}]"
            ),
        },
    )

    changes = experiments.sync(
        root, sacct=lambda ids: {i: "COMPLETED" for i in ids}, github=_pr("exp:approved")
    )

    assert changes == [
        "2026-10-11-live: running -> results",
        "2026-10-11-mine: proposed -> approved (PR label exp:approved)",
        f"2026-10-11-mine: commit {HEAD} (approved PR head)",
    ]
    assert _meta(root, "2026-10-11-theirs")["status"] == "approved"


def test_new_from_linear_takes_the_runner_from_the_label(tmp_path, client, server, monkeypatch):
    server.add(12, state="Todo", title="bigger batch", labels=["runner:delta"])
    root = _tree(tmp_path, {})
    template = Path(experiments.REPO, "experiments", "TEMPLATE.md").read_text()
    (root / "experiments" / "TEMPLATE.md").write_text(template)
    monkeypatch.setattr(experiments, "REPO", root)
    monkeypatch.setattr(experiments.Linear, "from_env", classmethod(lambda cls, warn: client))

    args = ["new", "batch", "--date", "2026-10-11", "--from-linear", "SMA-12"]
    assert experiments.main([*args, "--runner", "tillicum"]) == 1
    assert not (root / "experiments" / "2026-10-11-batch").exists()
    assert experiments.main(args) == 0
    assert _meta(root, "2026-10-11-batch")["runner"] == "delta"


def test_new_without_linear_records_this_agents_runner(tmp_path, monkeypatch):
    root = _tree(tmp_path, {})
    template = Path(experiments.REPO, "experiments", "TEMPLATE.md").read_text()
    (root / "experiments" / "TEMPLATE.md").write_text(template)
    monkeypatch.setattr(experiments, "REPO", root)
    monkeypatch.setenv("VLM_RUNNER", "delta")
    assert experiments.main(["new", "idea", "--date", "2026-10-11"]) == 0
    spec = experiments.worktree_specs(root)[0]
    assert spec.meta["runner"] == "delta" and experiments.validate(spec) == []


def test_new_quotes_a_title_that_plain_yaml_would_misread(tmp_path, monkeypatch):
    root = _tree(tmp_path, {})
    template = Path(experiments.REPO, "experiments", "TEMPLATE.md").read_text()
    (root / "experiments" / "TEMPLATE.md").write_text(template)
    monkeypatch.setattr(experiments, "REPO", root)
    title = "Controls at 0.6B: R-SEP proper, 'joint' mass and N-none run twice"
    args = ["new", "idea", "--date", "2026-10-11", "--title", title, "--runner", "delta"]
    assert experiments.main(args) == 0
    spec = experiments.worktree_specs(root)[0]
    assert spec.meta["title"] == title and experiments.validate(spec) == []
    # A plain title stays unquoted, as the template writes it.
    assert experiments.yaml_scalar("Bigger batch at 0.6B") == "Bigger batch at 0.6B"


def test_link_labels_the_issue_for_a_non_default_runner(tmp_path, client, server):
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _spec_text(exp_id, runner="delta")})
    issue = experiments.link(experiments.worktree_specs(root)[0], client, root, title="t")
    assert server.issues[issue.identifier]["labels"] == ["experiment", "runner:delta"]
    assert _meta(root, exp_id)["runner"] == "delta"


def test_list_shows_and_filters_by_runner(tmp_path, monkeypatch, capsys):
    root = _tree(
        tmp_path,
        {
            "2026-10-11-a": _spec_text("2026-10-11-a", runner="delta"),
            "2026-10-11-b": _spec_text("2026-10-11-b"),
        },
    )
    monkeypatch.setattr(experiments, "REPO", root)
    flags = ["--no-slurm", "--no-branches", "--no-linear"]
    assert experiments.main(["list", *flags]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].split()[:3] == ["ID", "STATUS", "RUNNER"]
    assert {tuple(line.split()[:3]) for line in out[1:]} == {
        ("2026-10-11-a", "proposed", "delta"),
        ("2026-10-11-b", "proposed", "tillicum"),
    }
    assert experiments.main(["list", *flags, "--runner", "delta"]) == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()[1:]] == [
        "2026-10-11-a"
    ]


def test_launched_specs_name_a_cluster_with_a_profile(tmp_path):
    launched = {"status": "running", "commit": "abc1234", "jobs": "[{id: 1}]"}
    spec = experiments.parse_spec(
        "experiments/2026-10-11-a/README.md", _spec_text("2026-10-11-a", **launched)
    )
    assert any("needs cluster" in e for e in experiments.validate(spec))
    root = _tree(
        tmp_path, {"2026-10-11-a": _spec_text("2026-10-11-a", cluster="delta", **launched)}
    )
    assert any("no profile docs/clusters/delta.md" in p for p in experiments.check(root))
    (root / "docs" / "clusters").mkdir(parents=True)
    (root / "docs" / "clusters" / "delta.md").write_text("# Delta\n")
    assert not any("cluster" in p for p in experiments.check(root))


# --- W&B links on the issue ---------------------------------------------------------------

WANDB_RUNS = "wandb: {runs: {ce: 'https://wandb.ai/e/small-vlm/runs/abc'}}"


def _figures(root: Path, exp_id: str) -> None:
    figures = root / "experiments" / exp_id / "figures"
    figures.mkdir()
    for name in ("wandb-train-loss.png", "wandb-train-grad-norm.png", "other.png"):
        (figures / name).write_bytes(b"\x89PNG fake")


def test_the_results_comment_carries_wandb_links_and_curves_once(tmp_path, client, server):
    server.add(1, state="In Review", labels=["experiment"])
    exp_id = "2026-10-11-a"
    text = _spec_text(
        exp_id,
        status="results",
        pr=PR,
        linear="SMA-1",
        commit="abc1234",
        cluster="tillicum",
        jobs="[{id: 11}]",
        result="Yes.",
    )
    root = _tree(tmp_path, {exp_id: text.replace("---\n\n#", f"{WANDB_RUNS}\n---\n\n#")})
    _figures(root, exp_id)

    assert experiments.sync(root, sacct=_no_slurm, linear=client) == ["SMA-1: commented results"]
    comment = server.issues["SMA-1"]["comments"][-1]
    assert "results: Yes." in comment and "- ce: https://wandb.ai/e/small-vlm/runs/abc" in comment
    assert "groups/2026-10-11-a/workspace" in comment
    # Only the exported key curves are uploaded, and the upload never carries the key.
    assert [u[0] for u in server.uploads] == [
        "https://storage.example/put/1",
        "https://storage.example/put/2",
    ]
    headers = [{k.lower(): v for k, v in u[2].items()} for u in server.uploads]
    assert all("authorization" not in h and h["content-type"] == "image/png" for h in headers)
    assert comment.count("![wandb-train-") == 2 and "uploads.linear.app" in comment
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == []  # said once


def test_links_added_after_the_done_comment_get_a_comment_of_their_own(tmp_path, client, server):
    server.add(1, state="Done", labels=["experiment"])
    exp_id = "2026-10-06-old"
    text = _spec_text(exp_id, status="done", linear="SMA-1", commit="unrecorded", jobs="[{id: 1}]")
    text = text.replace("owner:", "result: It worked.\nowner:")
    root = _tree(tmp_path, {exp_id: text})
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == ["SMA-1: commented done"]

    path = root / "experiments" / exp_id / "README.md"
    path.write_text(path.read_text().replace("---\n\n#", f"{WANDB_RUNS}\n---\n\n#"))
    _figures(root, exp_id)
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == ["SMA-1: commented W&B links"]
    comment = server.issues["SMA-1"]["comments"][-1]
    assert comment.startswith(linear_api.MARKER) and "W&B: group" in comment
    assert "done:" not in comment and comment.count("![") == 2
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == []


# --- the TL;DR block, needs-decision, and stale copies ------------------------------------


def _results_spec(exp_id: str, **extra: str) -> str:
    return _spec_text(
        exp_id,
        status="results",
        pr=PR,
        linear="SMA-1",
        branch=f"exp/sma-1-{exp_id}",
        commit="abc1234",
        cluster="tillicum",
        jobs="[{id: 11}]",
        result="Yes, by 3 points.",
        **extra,
    )


def test_a_stale_proposed_copy_never_reposts_over_a_newer_stage(tmp_path, client, server, capsys):
    # SMA-47: after the results comment, a sync from an old copy of the spec re-sent the
    # proposed comment (and would move the issue back to Todo), burying the result.
    issue = server.add(1, state="In Review", labels=["experiment"])
    issue["comments"] = [
        f"{linear_api.MARKER}\n\nproposed: spec x, PR {PR}. Runner seed runs it from the PR.",
        f"{linear_api.MARKER}\n\nresults: Yes, by 3 points.\n\nResults section: x",
    ]
    exp_id = "2026-10-11-a"
    root = _tree(
        tmp_path,
        {exp_id: _spec_text(exp_id, pr=PR, linear="SMA-1", branch=f"exp/sma-1-{exp_id}")},
    )
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == []
    assert server.issues["SMA-1"]["state"] == "In Review"
    assert len(server.issues["SMA-1"]["comments"]) == 2
    assert "already has the results comment" in capsys.readouterr().err
    assert not server.mutations("issueUpdate")


def test_main_copy_without_a_pr_is_behind_an_issue_with_the_proposed_comment(
    tmp_path, client, server
):
    description = f"{linear_api.MARKER}\n\nExperiment `x`: q?"
    issue = server.add(1, state="Todo", labels=["experiment"], description=description)
    issue["comments"] = [f"{linear_api.MARKER}\n\nproposed: spec x, PR {PR}."]
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _spec_text(exp_id, linear="SMA-1")})
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == []
    assert server.issues["SMA-1"]["description"] == description


def test_sync_keeps_one_tldr_block_on_top_and_rewrites_it_in_place(tmp_path, client, server):
    rest = "Experiment `x`: q?\n\n## Design\n\n| a | b |\n| -- | -- |\n| 1 | 2 |\n\n---\n\nafter"
    server.add(
        1, state="Running", labels=["experiment"], description=f"{linear_api.MARKER}\n\n{rest}"
    )
    exp_id = "2026-10-11-a"
    path = tmp_path / "repo" / "experiments" / exp_id / "README.md"
    root = _tree(tmp_path, {exp_id: _results_spec(exp_id)})

    changes = experiments.sync(root, sacct=_no_slurm, linear=client)
    assert changes[:2] == ["SMA-1: Running -> In Review", "SMA-1: TL;DR updated"]
    description = server.issues["SMA-1"]["description"]
    head, block_end, tail = description.partition("\n---\n")
    assert head.startswith(f"{linear_api.MARKER}\n\n**TL;DR**\n\n- **Status:** results in")
    assert "waiting for review (PR #7)" in head
    assert "- **Question:** Does the test pass?" in head
    assert "- **Answer:** Yes, by 3 points." in head  # the result line until tldr is filled
    assert "- **Meaning:** not written yet" in head and "- **Needs you:** none" in head
    assert tail.strip() == rest  # everything below the block is left as it was

    text = path.read_text().replace(
        "result:", "tldr: {answer: 'Yes: +3.0 points [1.2, 4.8].', meaning: 'Use it.'}\nresult:", 1
    )
    path.write_text(text)
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == ["SMA-1: TL;DR updated"]
    description = server.issues["SMA-1"]["description"]
    assert description.count("TL;DR") == 1
    assert "- **Answer:** Yes: +3.0 points [1.2, 4.8]." in description
    assert description.endswith(rest)
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == []  # idempotent

    # Linear re-renders the Markdown it stores; an escaped copy of the same block is current.
    server.issues["SMA-1"]["description"] = description.replace("[1.2", "\\[1.2").replace(
        "**TL;DR**", "\\*\\*TL;DR\\*\\*"
    )
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == []


def test_needs_decision_labels_the_issue_and_keeps_one_view(tmp_path, client, server):
    server.add(1, state="In Review", labels=["experiment"], description=linear_api.MARKER)
    exp_id = "2026-10-11-a"
    path = tmp_path / "repo" / "experiments" / exp_id / "README.md"
    decision = "tldr: {needs_decision: 'Include X-sig in the PT1 full runs?'}\nresult:"
    root = _tree(tmp_path, {exp_id: _results_spec(exp_id).replace("result:", decision, 1)})

    changes = experiments.sync(root, sacct=_no_slurm, linear=client)
    assert "SMA-1: labeled needs-decision" in changes
    assert "needs-decision" in server.issues["SMA-1"]["labels"]
    assert (
        "- **Needs you:** Include X-sig in the PT1 full runs?"
        in server.issues["SMA-1"]["description"]
    )
    assert server.views == [("Needs decision", "view-0")]
    assert server.view_filters == [{"labels": {"name": {"eq": "needs-decision"}}}]
    assert experiments.sync(root, sacct=_no_slurm, linear=client) == []

    path.write_text(path.read_text().replace(decision, "result:"))
    changes = experiments.sync(root, sacct=_no_slurm, linear=client)
    assert changes == ["SMA-1: TL;DR updated", "SMA-1: removed needs-decision"]
    assert "needs-decision" not in server.issues["SMA-1"]["labels"]
    assert len(server.views) == 1


def test_tldr_never_marks_a_captains_unadopted_description(tmp_path, client, server, capsys):
    server.add(1, state="In Review", labels=["experiment"], description="captain's words")
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _results_spec(exp_id)})
    experiments.sync(root, sacct=_no_slurm, linear=client)
    assert server.issues["SMA-1"]["description"] == "captain's words"
    assert "not adopted yet" in capsys.readouterr().err


def test_adopting_again_keeps_the_tldr_block(client, server):
    block = "**TL;DR** · running\n\n- **Question:** q\n\n---"
    description = (
        f"{linear_api.MARKER}\n\n{block}\n\n{experiments.ORIGINAL_HEADING}\n\nDo X.\n\n"
        f"{experiments.PLAN_HEADING}\n\nold plan"
    )
    server.add(12, description=description)
    experiments.adopt(client, "SMA-12", plan="new plan")
    new = server.issues["SMA-12"]["description"]
    assert new.startswith(f"{linear_api.MARKER}\n\n{block}\n\n{experiments.ORIGINAL_HEADING}")
    assert new.endswith("new plan") and "Do X." in new


def test_sync_only_touches_the_named_experiments(tmp_path, client, server):
    for n in (1, 2):
        server.add(n, state="Running", labels=["experiment"])
    root = _tree(
        tmp_path,
        {
            "2026-10-11-a": _results_spec("2026-10-11-a"),
            "2026-10-11-b": _results_spec("2026-10-11-b").replace("SMA-1", "SMA-2"),
        },
    )
    changes = experiments.sync(root, sacct=_no_slurm, linear=client, only=["SMA-2"])
    assert changes and all(c.startswith("SMA-2") for c in changes)
    assert server.issues["SMA-1"]["state"] == "Running"


@pytest.mark.parametrize(
    "tldr, ok",
    [
        ("{question: q, answer: a, meaning: m, needs_decision: ''}", True),
        ("{answer: a, verdict: b}", False),
        ("[a, b]", False),
        ("{answer: [a]}", False),
        ("{progress: p, eta: tomorrow, setup: {Model: Qwen3-0.6B, Steps: 22667}}", True),
        ("{setup: [Model, Steps]}", False),
        ("{setup: {Arms: [a, b]}}", False),
    ],
)
def test_validate_checks_the_tldr_block(tldr, ok):
    spec = experiments.parse_spec(
        "experiments/2026-10-11-a/README.md", _spec_text("2026-10-11-a", tldr=tldr)
    )
    problems = [p for p in experiments.validate(spec) if p.startswith("tldr")]
    assert (problems == []) is ok


def test_the_tldr_shows_status_with_job_counts_eta_and_a_setup_table(tmp_path, client, server):
    description = (
        f"{linear_api.MARKER}\n\nExperiment `2026-10-11-a`: q?\n\n"
        "Spec and record: `experiments/2026-10-11-a/README.md` (pushed with the PR)\n"
        "PR: not open yet\n\n## Design\n\nPR: this line is the captain's and stays."
    )
    server.add(1, state="Running", labels=["experiment"], description=description)
    exp_id = "2026-10-11-a"
    tldr = (
        "tldr:\n  eta: about 6 h\n  setup:\n    Model: Qwen3-0.6B, fully trainable\n"
        "    Steps x batch: 22,667 x 64k tokens\n    Seeds: '42, 43'\n"
    )
    root = _tree(
        tmp_path,
        {
            exp_id: _spec_text(
                exp_id,
                status="running",
                pr=PR,
                linear="SMA-1",
                branch=f"exp/sma-1-{exp_id}",
                commit="abc1234",
                cluster="tillicum",
                jobs="[{id: 11}, {id: 12}, {id: 13}, {id: 14}]",
            ).replace("---\n\n#", f"{tldr}---\n\n#", 1)
        },
    )
    states = {11: "COMPLETED", 12: "RUNNING", 13: "PENDING", 14: "FAILED"}
    experiments.sync(root, sacct=lambda ids: states, linear=client)
    text = server.issues["SMA-1"]["description"]
    assert (
        "- **Status:** running on tillicum: 1 of 4 jobs done, 2 running or queued, 1 failed; "
        "ETA about 6 h"
    ) in text
    assert "| Setup | |\n| --- | --- |\n| Model | Qwen3-0.6B, fully trainable |" in text
    assert "| Steps x batch | 22,667 x 64k tokens |\n| Seeds | 42, 43 |\n\n---" in text
    # The record and PR lines catch up with the open PR; text elsewhere is left alone.
    assert f"Spec and record: https://github.com/leo1oel/small-vlm/blob/exp/sma-1-{exp_id}/" in text
    assert f"\nPR: {PR}\n" in text and "not open yet" not in text
    assert text.endswith("PR: this line is the captain's and stays.")

    # Linear stores bare URLs as [url](<url>); that is not a change to rewrite.
    linked = re.sub(r"(https://\S+)", r"[\1](<\1>)", text)
    server.issues["SMA-1"]["description"] = linked
    assert experiments.sync(root, sacct=lambda ids: states, linear=client) == []

    states[12] = states[13] = "COMPLETED"
    assert experiments.sync(root, sacct=lambda ids: states, linear=client) == [
        "SMA-1: TL;DR updated"
    ]
    assert "3 of 4 jobs done, 1 failed; ETA" in server.issues["SMA-1"]["description"]
    assert experiments.sync(root, sacct=lambda ids: states, linear=client) == []


def test_another_runners_running_spec_shows_its_own_progress(tmp_path, client, server, monkeypatch):
    server.add(
        2, state="Running", labels=["experiment", "runner:seed"], description=linear_api.MARKER
    )
    spec = _branch_spec(
        "2026-10-11-run",
        status="running",
        runner="seed",
        cluster="merlin",
        linear="SMA-2",
        pr=PR,
        branch="exp/sma-2-2026-10-11-run",
        commit="abc1234",
        jobs="[{id: 11}, {id: a1b2}]",
        tldr="{progress: 'training done; judging 3 of 10 arms'}",
    )
    monkeypatch.setattr(experiments, "branch_specs", lambda root: [spec])
    root = _tree(tmp_path, {})
    experiments.sync(root, sacct=lambda ids: {11: "RUNNING"}, linear=client, branches=True)
    assert (
        "- **Status:** running on merlin: training done; judging 3 of 10 arms\n"
        in server.issues["SMA-2"]["description"]
    )


def _running(jobs: str, **extra: str) -> Any:
    text = _spec_text(
        "2026-10-11-run", status="running", cluster="merlin", runner="seed", jobs=jobs, **extra
    )
    return experiments.parse_spec("experiments/2026-10-11-run/README.md", text)


def test_status_line_does_not_count_smoke_and_preparation_jobs_as_the_run():
    spec = _running(
        "[{id: a1, arm: n2a-s42, kind: smoke-judge}, {id: a2, arm: n2a-s42, kind: init},"
        " {id: a3, arm: assembly-s42, kind: cpu-assembly}]",
        gpu_budget="4 jobs x 4 GPUs x about 0.4 h",
        tldr="{progress: 'smoke passed; formal runs paused by the runner'}",
    )
    assert experiments.status_line(spec) == (
        "approved, preparing on merlin: formal runs 0 of 4 submitted "
        "(plus 1 smoke and 2 preparation jobs); smoke passed; formal runs paused by the runner"
    )
    # Without a planned count in gpu_budget the line still says no formal run is in.
    spec.meta.pop("gpu_budget")
    assert experiments.status_line(spec).startswith(
        "approved, preparing on merlin: no formal runs submitted yet (plus 1 smoke"
    )


def test_status_line_leads_with_formal_runs_and_their_slurm_states():
    spec = _running(
        "[{id: 11, kind: train}, {id: 12, kind: train}, {id: 13, kind: eval},"
        " {id: 14, kind: judge}, {id: 15, kind: smoke}]",
        gpu_budget="2 jobs x 4 GPUs",
    )
    assert experiments.status_line(spec) == (
        "running on merlin: formal runs 2 of 2 submitted (plus 1 smoke and 2 evaluation jobs)"
    )
    states = {11: "COMPLETED", 12: "RUNNING", 13: "PENDING"}
    assert experiments.status_line(spec, states) == (
        "running on merlin: formal runs 1 of 2 done, 1 running or queued "
        "(plus 1 smoke and 2 evaluation jobs)"
    )


def test_status_line_without_job_kinds_keeps_the_plain_job_count():
    spec = _running("[{id: 11}, {id: 12}]", tldr="{progress: 'training 1 of 2 done'}")
    assert experiments.status_line(spec) == "running on merlin: training 1 of 2 done"
    spec.meta["tldr"] = {}
    assert experiments.status_line(spec, {11: "COMPLETED"}) == "running on merlin: 1 of 2 jobs done"
    # In a spec that records kinds, an entry without one counts as a formal run.
    spec.meta["jobs"] = [{"id": 11}, {"id": 12, "kind": "smoke"}]
    assert experiments.status_line(spec) == (
        "running on merlin: formal runs 1 submitted (plus 1 smoke job)"
    )


def test_smoke_jobs_alone_neither_start_nor_finish_the_run():
    smoke = "[{id: 11, kind: smoke}, {id: 12, kind: init}]"
    done = {11: "COMPLETED", 12: "COMPLETED"}
    approved = experiments.parse_spec(
        "experiments/2026-10-11-run/README.md",
        _spec_text("2026-10-11-run", status="approved", jobs=smoke),
    )
    assert experiments.next_status(approved, done) == "approved"
    assert experiments.next_status(_running(smoke), done) == "running"
    formal = _running("[{id: 11, kind: smoke}, {id: 13, kind: train}]")
    assert experiments.next_status(formal, {**done, 13: "RUNNING"}) == "running"
    assert experiments.next_status(formal, {**done, 13: "COMPLETED"}) == "results"
    approved.meta["jobs"] = formal.meta["jobs"]
    assert experiments.next_status(approved, {13: "PENDING"}) == "running"


def test_formal_runs_moved_to_the_log_still_count_as_done():
    # SMA-22 on seed's branch: the four finished trainings left `jobs:` for the Log, and
    # only the formal judges that read their checkpoints stay listed.
    spec = _running(
        "[{id: 3ebfd1386290c638, arm: n2a-s42, kind: judge},"
        " {id: 5c4683c83001ccb9, arm: n2a-s43, kind: judge},"
        " {id: 27d30acbb2cba6c6, arm: n2b-s42, kind: judge},"
        " {id: c50b08afd19cb626, arm: n2b-s43, kind: judge}]",
        gpu_budget="4 jobs x 4 GPUs x about 0.4 h, about 6 GPU-h, plus two CPU jobs",
        tldr="{progress: 'four 2000-step trainings and 12 judge passes collected'}",
    )
    assert experiments.status_line(spec) == (
        "running on merlin: formal runs 4 of 4 done (plus 4 evaluation jobs); "
        "four 2000-step trainings and 12 judge passes collected"
    )
    spec.meta.pop("gpu_budget")
    assert experiments.status_line(spec).startswith("running on merlin: formal runs done (plus 4")
    # On Slurm the same record finishes the run once its evaluation jobs complete.
    slurm = _running("[{id: 21, kind: judge}, {id: 22, kind: eval-scores}]")
    assert experiments.next_status(slurm, {21: "COMPLETED", 22: "RUNNING"}) == "running"
    assert experiments.next_status(slurm, {21: "COMPLETED", 22: "COMPLETED"}) == "results"
    # Before approval, evaluation jobs alone are no formal run.
    approved = experiments.parse_spec(
        spec.path, spec.text.replace("status: running", "status: approved")
    )
    assert experiments.status_line(approved).startswith("approved, preparing on merlin")


def test_seed_job_kinds_group_into_formal_evaluation_and_smoke():
    # SMA-10 on seed's branch: judge-recovery and eval-scores are evaluation, train formal.
    spec = _running(
        "[{id: 48cdcb96916d893c, arm: x-dist-s42, kind: judge-recovery},"
        " {id: 8013b505535c99cc, arm: x-none-s42, kind: judge},"
        " {id: d19dead62d1739c4f, arm: x-none-s43-22667-scores-a01, kind: eval},"
        " {id: 9de39791c30eaa7b, arm: x-dist-s42, kind: eval-scores},"
        " {id: 536a725c5ea5de57, arm: x-dist-s42, kind: eval-captions},"
        " {id: 69f17e0385cc6aec, arm: x-dist-s42, kind: train},"
        " {id: 0b5d21e3cd5c1494, arm: x-dist-s43, kind: train},"
        " {id: 1397f86707a79cf7, arm: n2a-s42, kind: smoke-judge},"
        " {id: ec7e6722b31099e4, arm: assembly-s42, kind: cpu-assembly}]",
        gpu_budget="10 jobs x 4 GPUs x 2.5-4 h, about 122 GPU-h",
    )
    groups = experiments.grouped_jobs(spec)
    assert groups is not None
    assert {g: len(jobs) for g, jobs in groups.items()} == {
        "formal": 2,
        "smoke": 1,
        "prep": 1,
        "eval": 5,
    }
    assert experiments.status_line(spec) == (
        "running on merlin: formal runs 2 of 10 submitted "
        "(plus 1 smoke, 1 preparation and 5 evaluation jobs)"
    )


# --- results -> done once the PR merged ---------------------------------------------------


def _merged(state: str) -> Any:
    return lambda url: {"labels": ["experiment", "exp:results"], "head": HEAD, "state": state}


def test_sync_marks_merged_results_done_for_every_runner(tmp_path, client, server):
    # SMA-11 (tillicum) and SMA-47 (seed) kept "results in, waiting for review" on main
    # after their PRs merged, and the issue never got the record-on-main comment.
    server.add(1, state="Done", labels=["experiment"], description=f"{linear_api.MARKER}\n\nx")
    server.add(2, state="In Review", labels=["experiment", "runner:seed"])
    seed = _results_spec("2026-10-11-b", runner="seed")
    root = _tree(
        tmp_path,
        {
            "2026-10-11-a": _results_spec("2026-10-11-a"),
            "2026-10-11-b": seed.replace("linear: SMA-1", "linear: SMA-2"),
        },
    )

    changes = experiments.sync(root, sacct=_no_slurm, linear=client, github=_merged("MERGED"))

    assert changes == [
        "2026-10-11-a: results -> done (PR #7 merged)",
        "2026-10-11-b: results -> done (PR #7 merged)",
        "SMA-1: TL;DR updated",
        "SMA-1: commented done",
        "SMA-2: In Review -> Done",
        "SMA-2: commented done",
    ]
    assert _meta(root, "2026-10-11-a")["status"] == "done"
    assert _meta(root, "2026-10-11-b")["status"] == "done"
    assert "- **Status:** done; the record is on main" in server.issues["SMA-1"]["description"]
    done = server.issues["SMA-2"]["comments"][-1]
    assert done.startswith(linear_api.MARKER) and "done: Yes, by 3 points." in done
    assert "/blob/main/experiments/2026-10-11-b/README.md" in done
    assert experiments.sync(root, sacct=_no_slurm, linear=client, github=_merged("MERGED")) == []


def test_an_open_or_unmerged_results_pr_stays_in_review(tmp_path):
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _results_spec(exp_id)})
    for state in ("OPEN", "CLOSED"):
        assert experiments.sync(root, sacct=_no_slurm, github=_merged(state)) == []
        assert _meta(root, exp_id)["status"] == "results"


def _git_repo(root: Path) -> None:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"}
    env |= {
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }
    for args in (
        ["init", "-q", "-b", "main"],
        ["add", "-A"],
        ["commit", "-q", "-m", "results"],
        ["update-ref", "refs/remotes/origin/main", "HEAD"],
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, env=env)


def test_a_replacement_pr_that_put_the_results_on_main_marks_it_done(
    tmp_path, client, server, monkeypatch
):
    # SMA-47's PR #40 was closed when #64 squashed its branch into main with the
    # conflicts resolved; the spec still names #40.
    server.add(1, state="Done", labels=["experiment", "runner:seed"])
    exp_id = "2026-10-11-a"
    root = _tree(tmp_path, {exp_id: _results_spec(exp_id, runner="seed")})
    _git_repo(root)
    # The runner's unmerged branch copy, still at results, does not win over main's done.
    branch = experiments.parse_spec(
        f"experiments/{exp_id}/README.md",
        _results_spec(exp_id, runner="seed"),
        source=f"origin/exp/sma-1-{exp_id}",
    )
    monkeypatch.setattr(experiments, "branch_specs", lambda root: [branch])
    changes = experiments.sync(
        root, sacct=_no_slurm, linear=client, github=_merged("CLOSED"), branches=True
    )
    assert changes[0] == f"{exp_id}: results -> done (the record is on main)"
    assert _meta(root, exp_id)["status"] == "done"
    assert server.issues["SMA-1"]["comments"][-1].count("/blob/main/") == 1
    # Without GitHub the record on main is enough.
    (root / "experiments" / exp_id / "README.md").write_text(_results_spec(exp_id, runner="seed"))
    assert experiments.sync(root, sacct=_no_slurm) == [
        f"{exp_id}: results -> done (the record is on main)"
    ]
