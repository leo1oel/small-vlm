"""Tests for the Linear side of the experiment workflow (devtools/linear_api.py, experiments.py).

Every Linear request goes through a fake `urlopen` that plays a tiny in-memory Linear
GraphQL server, so these tests pin the requests the tooling sends (marker, no Approved,
idempotent comments) without the network or an API key.
"""

import importlib.util
import io
import json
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
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.fail: Exception | None = None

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
                            "labels": {"nodes": [{"id": "l-experiment", "name": "experiment"}]},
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
        elif "issueAddLabel" in query:
            issue = self._find(var["id"])
            assert issue is not None and var["label"] == "l-experiment"
            issue["labels"].append("experiment")
            data = {"issueAddLabel": {"success": True}}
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
