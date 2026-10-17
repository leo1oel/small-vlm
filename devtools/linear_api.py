"""Minimal Linear GraphQL client for the experiment workflow (docs/experiment-workflow.md).

`devtools/experiments.py` uses it to create or link one Linear issue per experiment,
mirror the spec status to the issue state, post short comments, and read the captain's
approval. The API key comes from `$LINEAR_API_KEY` or `~/.config/linear/api_key` and is
only ever sent in the Authorization header, never printed. Without a key, `Linear.from_env`
returns None, and callers skip Linear with a warning so the tooling still works offline.

Two rules are enforced here rather than left to callers, because the key acts as the
captain's own Linear user:

- every description and comment written through this client starts with `MARKER`, so
  firstmate's poller and the captain can tell agent text from captain text;
- no issue is ever moved or created into `APPROVED`, which only the captain may set.

It also keeps the `needs-decision` label and the team view listing the issues that carry it,
which `experiments.py sync` sets from a spec's `tldr.needs_decision`.

It also reads the `runner:<name>` label that says which agent runs an approved experiment
(docs/experiment-workflow.md#runners); an issue without one belongs to `DEFAULT_RUNNER`,
the captain's own agent on Tillicum. Only that agent holds a Linear key: agents on other
clusters work through GitHub alone, and its `experiments.py sync` mirrors their specs here.

Stdlib only, so it is safe on the login node.
"""

from __future__ import annotations

import json
import mimetypes
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENDPOINT = "https://api.linear.app/graphql"
TEAM_KEY = "SMA"
LABEL = "experiment"
MARKER = "🤖 firstmate"
RUNNER_PREFIX = "runner:"
DEFAULT_RUNNER = "tillicum"
RUNNER_COLOR = "#4cb782"
# The label on issues waiting for a human decision, and the team view that lists them.
DECISION_LABEL = "needs-decision"
DECISION_COLOR = "#f2994a"
DECISION_VIEW = "Needs decision"
VIEW_URL = "https://linear.app/leonardo6/view/{}"
APPROVED = "Approved"
KEY_FILE = Path("~/.config/linear/api_key")
TIMEOUT_S = 20

UrlOpen = Callable[..., Any]


class LinearError(RuntimeError):
    """A failed Linear request; the message never contains the API key."""


@dataclass
class Issue:
    id: str
    identifier: str
    url: str
    title: str
    state: str
    state_type: str  # backlog, unstarted, started, completed, canceled, duplicate
    description: str = ""
    labels: list[str] = field(default_factory=list)

    @property
    def closed(self) -> bool:
        return self.state_type in ("completed", "canceled", "duplicate")


def marked(text: str) -> str:
    """Prefix agent-written text with the marker unless it already starts with it."""
    return text if text.startswith(MARKER) else f"{MARKER}\n\n{text}"


def runner_label(runner: str) -> str:
    return f"{RUNNER_PREFIX}{runner}"


def issue_runner(issue: Issue) -> str | None:
    """The runner the issue's `runner:<name>` label names, or None when it has none."""
    runners = sorted(
        label.removeprefix(RUNNER_PREFIX)
        for label in issue.labels
        if label.startswith(RUNNER_PREFIX)
    )
    if len(runners) > 1:
        raise LinearError(
            f"{issue.identifier} has several runner labels ({', '.join(runners)}); "
            "the captain keeps exactly one"
        )
    return runners[0] if runners else None


def read_key() -> str | None:
    key = os.environ.get("LINEAR_API_KEY", "").strip()
    if key:
        return key
    try:
        return KEY_FILE.expanduser().read_text().strip() or None
    except OSError:
        return None


_ISSUE_FIELDS = "id identifier url title description state { name type } labels { nodes { name } }"


def _issue(node: dict[str, Any]) -> Issue:
    return Issue(
        id=node["id"],
        identifier=node["identifier"],
        url=node["url"],
        title=node["title"],
        state=node["state"]["name"],
        state_type=node["state"]["type"],
        description=node.get("description") or "",
        labels=[label["name"] for label in node["labels"]["nodes"]],
    )


class Linear:
    def __init__(self, key: str, team_key: str = TEAM_KEY, urlopen: UrlOpen | None = None):
        self._key = key
        self.team_key = team_key
        self._urlopen = urlopen or urllib.request.urlopen
        self._team: dict[str, Any] | None = None

    def __repr__(self) -> str:  # keep the key out of tracebacks and debug prints
        return f"Linear(team_key={self.team_key!r})"

    @classmethod
    def from_env(cls, warn: Callable[[str], None], urlopen: UrlOpen | None = None) -> Linear | None:
        key = read_key()
        if key is None:
            warn(f"no Linear API key ($LINEAR_API_KEY or {KEY_FILE}); skipping Linear")
            return None
        return cls(key, urlopen=urlopen)

    def query(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        request = urllib.request.Request(
            ENDPOINT,
            data=json.dumps({"query": query, "variables": variables or {}}).encode(),
            headers={"Content-Type": "application/json", "Authorization": self._key},
        )
        try:
            with self._urlopen(request, timeout=TIMEOUT_S) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise LinearError(f"Linear API returned HTTP {error.code}") from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise LinearError(f"Linear API unreachable: {type(error).__name__}") from None
        if payload.get("errors"):
            messages = "; ".join(str(e.get("message", e)) for e in payload["errors"])
            raise LinearError(f"Linear API error: {messages}")
        return payload["data"]

    def team(self) -> dict[str, Any]:
        """The team's id plus its workflow states and labels by name, fetched once."""
        if self._team is None:
            data = self.query(
                "query($key: String!) { teams(filter: {key: {eq: $key}}) { nodes {"
                " id states { nodes { id name } } labels { nodes { id name } } } } }",
                {"key": self.team_key},
            )
            nodes = data["teams"]["nodes"]
            if not nodes:
                raise LinearError(f"Linear team {self.team_key} not found")
            node = nodes[0]
            self._team = {
                "id": node["id"],
                "states": {s["name"]: s["id"] for s in node["states"]["nodes"]},
                "labels": {s["name"]: s["id"] for s in node["labels"]["nodes"]},
            }
        return self._team

    def _state_id(self, state: str) -> str:
        if state == APPROVED:
            raise LinearError(f"only the captain moves an issue to {APPROVED}")
        states = self.team()["states"]
        if state not in states:
            raise LinearError(f"Linear team {self.team_key} has no state {state!r}")
        return states[state]

    def _label_id(self, name: str, create: bool = False, color: str = RUNNER_COLOR) -> str:
        labels = self.team()["labels"]
        if name not in labels:
            if not create:
                raise LinearError(f"Linear team {self.team_key} has no label {name!r}")
            data = self.query(
                "mutation($input: IssueLabelCreateInput!) { issueLabelCreate(input: $input) {"
                " issueLabel { id name } } }",
                {"input": {"teamId": self.team()["id"], "name": name, "color": color}},
            )
            labels[name] = data["issueLabelCreate"]["issueLabel"]["id"]
        return labels[name]

    def issue(self, identifier: str) -> Issue:
        data = self.query(
            f"query($id: String!) {{ issue(id: $id) {{ {_ISSUE_FIELDS} }} }}", {"id": identifier}
        )
        if not data.get("issue"):
            raise LinearError(f"Linear issue {identifier} not found")
        return _issue(data["issue"])

    def create_issue(self, title: str, description: str, state: str) -> Issue:
        team = self.team()
        data = self.query(
            "mutation($input: IssueCreateInput!) { issueCreate(input: $input) {"
            f" issue {{ {_ISSUE_FIELDS} }} }} }}",
            {
                "input": {
                    "teamId": team["id"],
                    "title": title,
                    "description": marked(description),
                    "stateId": self._state_id(state),
                    "labelIds": [self._label_id(LABEL)],
                }
            },
        )
        return _issue(data["issueCreate"]["issue"])

    def set_state(self, issue: Issue, state: str) -> None:
        self.query(
            "mutation($id: String!, $state: String!) {"
            " issueUpdate(id: $id, input: {stateId: $state}) { success } }",
            {"id": issue.id, "state": self._state_id(state)},
        )
        issue.state = state

    def update_issue(
        self, issue: Issue, title: str | None = None, description: str | None = None
    ) -> None:
        """Rewrite the title and/or description; a new description is marked."""
        fields: dict[str, str] = {}
        if title is not None:
            fields["title"] = title
        if description is not None:
            fields["description"] = marked(description)
        if not fields:
            return
        self.query(
            "mutation($id: String!, $input: IssueUpdateInput!) {"
            " issueUpdate(id: $id, input: $input) { success } }",
            {"id": issue.id, "input": fields},
        )
        issue.title = fields.get("title", issue.title)
        issue.description = fields.get("description", issue.description)

    def add_label(
        self, issue: Issue, name: str = LABEL, create: bool = False, color: str = RUNNER_COLOR
    ) -> None:
        if name in issue.labels:
            return
        self.query(
            "mutation($id: String!, $label: String!) {"
            " issueAddLabel(id: $id, labelId: $label) { success } }",
            {"id": issue.id, "label": self._label_id(name, create=create, color=color)},
        )
        issue.labels.append(name)

    def remove_label(self, issue: Issue, name: str) -> None:
        if name not in issue.labels:
            return
        self.query(
            "mutation($id: String!, $label: String!) {"
            " issueRemoveLabel(id: $id, labelId: $label) { success } }",
            {"id": issue.id, "label": self._label_id(name)},
        )
        issue.labels.remove(name)

    def ensure_label_view(self, name: str, label: str) -> str:
        """The URL of the shared team view listing the issues labeled `label`, created once."""
        team = self.team()
        if "view" not in team:
            data = self.query(
                "query { customViews(first: 250) { nodes { name slugId team { id } } } }"
            )
            found = [
                node["slugId"]
                for node in data["customViews"]["nodes"]
                if node["name"] == name and (node.get("team") or {}).get("id") == team["id"]
            ]
            if not found:
                data = self.query(
                    "mutation($input: CustomViewCreateInput!) { customViewCreate(input: $input) {"
                    " customView { slugId } } }",
                    {
                        "input": {
                            "name": name,
                            "teamId": team["id"],
                            "shared": True,
                            "filterData": {"labels": {"name": {"eq": label}}},
                        }
                    },
                )
                found = [data["customViewCreate"]["customView"]["slugId"]]
            team["view"] = VIEW_URL.format(found[0])
        return team["view"]

    def set_runner(self, issue: Issue, runner: str) -> None:
        """Label an issue that has no runner yet with `runner:<runner>`, creating the label.

        The captain reassigns runners; an agent only fills an empty slot, so an issue that
        already names another runner is refused rather than relabeled.
        """
        current = issue_runner(issue)
        if current is not None and current != runner:
            raise LinearError(f"{issue.identifier} already belongs to {runner_label(current)}")
        self.add_label(issue, runner_label(runner), create=True)

    def comments(self, issue: Issue) -> list[str]:
        data = self.query(
            "query($id: String!) { issue(id: $id) { comments(first: 100) { nodes { body } } } }",
            {"id": issue.id},
        )
        return [node["body"] for node in data["issue"]["comments"]["nodes"]]

    def upload(self, path: Path) -> str:
        """Upload a file (a figure for a comment) to Linear's storage; return its asset URL."""
        data = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        reply = self.query(
            "mutation($type: String!, $name: String!, $size: Int!) {"
            " fileUpload(contentType: $type, filename: $name, size: $size) {"
            " success uploadFile { uploadUrl assetUrl headers { key value } } } }",
            {"type": content_type, "name": path.name, "size": len(data)},
        )
        target = reply["fileUpload"]["uploadFile"]
        headers = {"Content-Type": content_type, "Cache-Control": "public, max-age=31536000"}
        headers.update({h["key"]: h["value"] for h in target["headers"]})
        request = urllib.request.Request(
            target["uploadUrl"], data=data, headers=headers, method="PUT"
        )
        try:
            with self._urlopen(request, timeout=TIMEOUT_S):
                pass
        except (urllib.error.URLError, OSError) as error:
            raise LinearError(
                f"Linear upload of {path.name} failed: {type(error).__name__}"
            ) from None
        return target["assetUrl"]

    def comment(self, issue: Issue, body: str) -> None:
        self.query(
            "mutation($input: CommentCreateInput!) { commentCreate(input: $input) { success } }",
            {"input": {"issueId": issue.id, "body": marked(body)}},
        )
