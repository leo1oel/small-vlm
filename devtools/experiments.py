"""Experiment registry: list, validate, and refresh the experiments under experiments/.

Each experiment is a directory `experiments/<id>/` whose `README.md` opens with YAML
front matter (copy `experiments/TEMPLATE.md`; the lifecycle is in
docs/experiment-workflow.md). The front matter is the machine-readable part; the
Markdown body is the human record. Each experiment also has one Linear issue (team SMA,
label `experiment`), named by the spec's `linear:` field, where the captain discusses and
approves it.

    uv run --no-sync python devtools/experiments.py list         # every experiment, live Slurm and Linear state
    uv run --no-sync python devtools/experiments.py sync         # read approval, advance status from sacct, mirror to Linear
    uv run --no-sync python devtools/experiments.py render       # re-render the experiments/README.md table
    uv run --no-sync python devtools/experiments.py check        # validate specs and the table
    uv run --no-sync python devtools/experiments.py adopt SMA-12 --title "<precise title>" [--plan plan.md]
    uv run --no-sync python devtools/experiments.py comment SMA-12 (--body "<text>" | --file note.md)
    uv run --no-sync python devtools/experiments.py new <slug> [--from-linear SMA-12 | --create-linear]
    uv run --no-sync python devtools/experiments.py link <id> (--issue SMA-12 | --create)

`list` also reads specs from unmerged `exp/*` branches (local and `origin/`), so an
experiment that only exists on an open PR still shows up. Fetch first to see other
agents' branches. `sync` moves status forward along three edges: proposed -> approved
when the captain moved the Linear issue to Approved or labeled the PR `exp:approved`
(recording the PR head as `commit:`), approved -> running when a listed job exists, and
running -> results when every listed job COMPLETED. results -> done stays manual. It then
mirrors the status to the Linear issue state and posts a short comment for each new
stage. Linear and GitHub are optional: without a key, network or `gh`, those steps are
skipped with a warning. Stdlib plus PyYAML only, so it is safe on the login node.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from linear_api import APPROVED, MARKER, Issue, Linear, LinearError, marked

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = "experiments"
STATUSES = ("proposed", "approved", "running", "results", "done", "abandoned")
# Statuses at which the run has been launched, so code commit and jobs must be recorded.
LAUNCHED = ("running", "results", "done")
REQUIRED = ("id", "title", "status", "owner", "question")
ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
LINEAR_RE = re.compile(r"^[A-Z][A-Z0-9]*-\d+$")
GITHUB_REPO = "https://github.com/leo1oel/small-vlm"
LINEAR_ISSUE_URL = "https://linear.app/leonardo6/issue/{}"
# Linear workflow state for each spec status. `approved` has none: only the captain moves
# an issue to Approved, and an approval given on GitHub leaves the issue where it is.
LINEAR_STATE = {
    "proposed": "Todo",
    "running": "Running",
    "results": "In Review",
    "done": "Done",
    "abandoned": "Canceled",
}
APPROVED_LABEL = "exp:approved"
# An adopted captain request keeps the captain's words verbatim under ORIGINAL_HEADING and
# the agent's clarified plan under PLAN_HEADING (docs/experiment-workflow.md).
ORIGINAL_HEADING = "## Original request"
PLAN_HEADING = "## Plan"
PLAN_PLACEHOLDER = (
    "Being clarified in the comments; this section holds the agreed plan once the captain "
    "and the agent settle it."
)
ACTIVE_STATES = {
    "PENDING",
    "RUNNING",
    "REQUEUED",
    "RESIZING",
    "SUSPENDED",
    "CONFIGURING",
    "COMPLETING",
}
START, END = "<!-- registry:start -->", "<!-- registry:end -->"
TABLE_ORDER = ("running", "approved", "proposed", "results", "done", "abandoned")

SacctFn = Callable[[list[int]], dict[int, str]]
# `gh pr view` for one PR URL: {"labels": [...], "head": sha}, or None when unavailable.
GithubFn = Callable[[str], "dict[str, Any] | None"]


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


@dataclass
class Spec:
    path: str  # repository-relative path of the README.md
    meta: dict[str, Any]
    text: str
    source: str = "worktree"  # or the git ref it was read from

    @property
    def id(self) -> str:
        return str(self.meta.get("id", ""))

    @property
    def status(self) -> str:
        return str(self.meta.get("status", ""))

    @property
    def linear(self) -> str:
        return str(self.meta.get("linear") or "").strip()

    @property
    def job_ids(self) -> list[int]:
        return [
            int(job["id"])
            for job in self.meta.get("jobs") or []
            if isinstance(job, dict) and "id" in job
        ]


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Return (front matter, body); raise ValueError when the file has none."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError("missing YAML front matter (first line must be ---)")
    for end, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            meta = yaml.safe_load("".join(lines[1:end])) or {}
            if not isinstance(meta, dict):
                raise ValueError("front matter is not a mapping")
            return meta, "".join(lines[end + 1 :])
    raise ValueError("front matter is not closed with ---")


def parse_spec(path: str, text: str, source: str = "worktree") -> Spec:
    meta, _ = split_front_matter(text)
    return Spec(path=path, meta=meta, text=text, source=source)


def worktree_specs(root: Path = REPO) -> list[Spec]:
    return [
        parse_spec(str(p.relative_to(root)), p.read_text())
        for p in sorted((root / EXPERIMENTS).glob("*/README.md"))
    ]


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
    )


def branch_specs(root: Path = REPO) -> list[Spec]:
    """Specs that unmerged `exp/*` branches changed since forking from HEAD, newest commit per id."""
    refs = _git(
        root,
        "for-each-ref",
        "--format=%(committerdate:unix) %(refname)",
        "refs/heads/exp/",
        "refs/remotes/origin/exp/",
    ).stdout.split()
    best: dict[str, tuple[int, Spec]] = {}
    for stamp, ref in zip(refs[::2], refs[1::2], strict=True):
        if _git(root, "merge-base", "--is-ancestor", ref, "HEAD").returncode == 0:
            continue
        short = ref.removeprefix("refs/heads/").removeprefix("refs/remotes/")
        # Three-dot diff: only files the branch itself changed, not specs it inherited.
        names = _git(root, "diff", "--name-only", f"HEAD...{ref}", "--", EXPERIMENTS).stdout.split()
        for name in names:
            if not re.fullmatch(rf"{EXPERIMENTS}/[^/]+/README\.md", name):
                continue
            try:
                spec = parse_spec(name, _git(root, "show", f"{ref}:{name}").stdout, source=short)
            except (ValueError, yaml.YAMLError):
                continue
            if spec.id not in best or int(stamp) > best[spec.id][0]:
                best[spec.id] = (int(stamp), spec)
    return [spec for _, spec in best.values()]


def all_specs(root: Path = REPO, branches: bool = True) -> list[Spec]:
    """Worktree specs, overridden by newer unmerged branch copies of the same id."""
    specs = {spec.id: spec for spec in worktree_specs(root)}
    if branches:
        for spec in branch_specs(root):
            specs[spec.id] = spec
    return list(specs.values())


def validate(spec: Spec) -> list[str]:
    errors: list[str] = []
    meta = spec.meta
    for key in REQUIRED:
        if not str(meta.get(key) or "").strip():
            errors.append(f"missing {key}")
    if spec.id and not ID_RE.match(spec.id):
        errors.append(f"id {spec.id!r} is not YYYY-MM-DD-slug")
    if spec.id and Path(spec.path).parent.name != spec.id:
        errors.append(f"id {spec.id!r} does not match its directory")
    if spec.status and spec.status not in STATUSES:
        errors.append(f"status {spec.status!r} is not one of {', '.join(STATUSES)}")
    jobs = meta.get("jobs") or []
    if not isinstance(jobs, list) or not all(
        isinstance(j, dict) and isinstance(j.get("id"), int) for j in jobs
    ):
        errors.append("jobs must be a list of mappings with an integer id")
    pr = meta.get("pr")
    if pr and not str(pr).startswith("https://"):
        errors.append("pr must be a full https:// URL")
    if spec.linear and not LINEAR_RE.match(spec.linear):
        errors.append(f"linear {spec.linear!r} is not a Linear identifier like SMA-12")
    branch = str(meta.get("branch") or "")
    if spec.linear and branch and spec.linear.lower() not in branch.lower():
        errors.append(
            f"branch {branch!r} must contain {spec.linear.lower()} so Linear links the PR"
        )
    if spec.status in LAUNCHED:
        commit = str(meta.get("commit") or "")
        if not (SHA_RE.match(commit) or commit == "unrecorded"):
            errors.append(
                f"status {spec.status} needs commit: <sha> (or 'unrecorded' for backfilled runs)"
            )
        if not jobs:
            errors.append(f"status {spec.status} needs the Slurm jobs listed")
    if spec.status in ("results", "done") and not str(meta.get("result") or "").strip():
        errors.append(f"status {spec.status} needs a one-line result")
    return errors


def _cell(value: object) -> str:
    return " ".join(str(value or "").split()).replace("|", "\\|")


def ordered(specs: Iterable[Spec]) -> list[Spec]:
    """Active work first (running, approved, proposed, ...), newest first within a status."""
    rows = sorted(specs, key=lambda s: s.id, reverse=True)
    rows.sort(
        key=lambda s: TABLE_ORDER.index(s.status) if s.status in TABLE_ORDER else len(TABLE_ORDER)
    )
    return rows


def render_table(specs: Iterable[Spec]) -> str:
    lines = [
        "| Experiment | Status | Question | Linear | PR | Result |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for spec in ordered(specs):
        pr = spec.meta.get("pr")
        cells = [
            f"[{spec.id}]({spec.id}/README.md)",
            spec.status,
            _cell(spec.meta.get("question")),
            f"[{spec.linear}]({LINEAR_ISSUE_URL.format(spec.linear)})" if spec.linear else "",
            f"[PR]({pr})" if pr else "",
            _cell(spec.meta.get("result")),
        ]
        # An empty cell is a single space, as markdownlint's compact table style wants.
        lines.append("|" + "|".join(f" {cell} " if cell else " " for cell in cells) + "|")
    return "\n".join(lines)


def replace_registry(readme: str, table: str) -> str:
    start, end = readme.find(START), readme.find(END)
    if start < 0 or end < start:
        raise ValueError(f"{EXPERIMENTS}/README.md lacks the {START} ... {END} markers")
    return f"{readme[: start + len(START)]}\n{table}\n{readme[end:]}"


def sacct_states(job_ids: list[int]) -> dict[int, str]:
    """Map each job id to its Slurm state (first word, e.g. 'CANCELLED by 1' -> CANCELLED)."""
    if not job_ids:
        return {}
    try:
        out = subprocess.run(
            ["sacct", "-X", "-n", "-P", "--format=JobID,State", "-j", ",".join(map(str, job_ids))],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}

    def rank(state: str) -> int:
        return 2 if state in ACTIVE_STATES else 0 if state == "COMPLETED" else 1

    states: dict[int, str] = {}
    for line in out.splitlines():
        job, _, state = line.partition("|")
        base = job.split("_")[0].split(".")[0]
        if base.isdigit() and state:
            # A job array reports the least-finished task: active, then failed, then completed.
            word = state.split()[0]
            if int(base) not in states or rank(word) > rank(states[int(base)]):
                states[int(base)] = word
    return states


def next_status(spec: Spec, states: dict[int, str]) -> str:
    """The Slurm-driven status for a spec, or its current status when no edge applies."""
    seen = [states[j] for j in spec.job_ids if j in states]
    if spec.status == "approved" and seen:
        return "running"
    if (
        spec.status == "running"
        and spec.job_ids
        and len(seen) == len(spec.job_ids)
        and all(s == "COMPLETED" for s in seen)
    ):
        return "results"
    return spec.status


def set_field(text: str, key: str, value: str, after: str | None = None) -> str:
    """Set a top-level front matter field, adding it after `after` (or at the end) if absent."""
    meta_end = text.index("\n---", 3)
    head = text[:meta_end]
    line = f"{key}: {value}"
    if re.search(rf"(?m)^{key}:", head):
        head = re.sub(rf"(?m)^{key}:.*$", lambda _: line, head, count=1)
    elif after and (anchor := re.search(rf"(?m)^{after}:.*$", head)):
        head = f"{head[: anchor.end()]}\n{line}{head[anchor.end() :]}"
    else:
        head = f"{head}\n{line}"
    return head + text[meta_end:]


def set_status(text: str, status: str) -> str:
    return set_field(text, "status", status)


def job_summary(spec: Spec, states: dict[int, str]) -> str:
    counts: dict[str, int] = {}
    for job in spec.job_ids:
        state = states.get(job, "?")
        counts[state] = counts.get(state, 0) + 1
    return ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "-"


def spec_url(spec: Spec) -> str:
    """GitHub URL of the spec: on main once done, else on its branch."""
    pr = str(spec.meta.get("pr") or "")
    repo = pr.split("/pull/")[0] if "/pull/" in pr else GITHUB_REPO
    branch = str(spec.meta.get("branch") or "")
    ref = branch if branch and spec.status not in ("done", "abandoned") else "main"
    return f"{repo}/blob/{ref}/{Path(spec.path).as_posix()}"


def branch_name(exp_id: str, identifier: str) -> str:
    """`exp/sma-12-<id>`: the Linear identifier in the branch is what links the PR."""
    return f"exp/{identifier.lower()}-{exp_id}"


def linear_state(spec: Spec) -> str | None:
    """The Linear state the spec's status maps to; a proposal waits in place for its PR."""
    if spec.status == "proposed" and not spec.meta.get("pr"):
        return None
    return LINEAR_STATE.get(spec.status)


def status_message(spec: Spec) -> str | None:
    """The one comment each stage leaves on the Linear issue (None: nothing to say)."""
    pr = spec.meta.get("pr")
    url = spec_url(spec)
    jobs = spec.job_ids
    result = _cell(spec.meta.get("result"))
    if spec.status == "proposed":
        if not pr:
            return None
        return (
            f"proposed: spec {url}, PR {pr}.\n\n"
            "Discuss here; review the code and spec diff on the PR. "
            f"Move this issue to {APPROVED} to approve running the PR head."
        )
    if spec.status == "running":
        commit = str(spec.meta.get("commit") or "?")[:12]
        ids = ", ".join(map(str, jobs))
        return f"running: {len(jobs)} Slurm jobs submitted ({ids}) at {commit}. Spec {url}"
    if spec.status == "results":
        if not result:
            return (
                f"jobs finished: all {len(jobs)} listed jobs completed; "
                f"evaluation and the Results write-up are next. Spec {url}"
            )
        return (
            f"results: {result}\n\nResults section: {url}\nPR: {pr or 'none'}\n\n"
            "Please review the Results; the experiment is done once the PR merges."
        )
    if spec.status == "done":
        return f"done: {result}\n\nRecord: {url}"
    if spec.status == "abandoned":
        return f"abandoned: the Log in {url} says why."
    return None


def _normalized(text: str) -> str:
    # Linear re-renders Markdown (escapes, autolinks), so compare letters and digits only.
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def already_said(message: str, texts: Iterable[str]) -> bool:
    needle = _normalized(message)
    return any(needle in _normalized(text) for text in texts)


def issue_description(spec: Spec) -> str:
    pr = spec.meta.get("pr")
    # An unpushed proposal has no GitHub URL yet; its PR comment will carry the links.
    if pr or spec.status in ("done", "abandoned"):
        record = spec_url(spec)
    else:
        record = f"`{spec.path}` (pushed with the PR)"
    lines = [
        f"Experiment `{spec.id}`: {_cell(spec.meta.get('question'))}",
        "",
        f"Spec and record: {record}",
        f"PR: {pr or ('not open yet' if spec.status == 'proposed' else 'none')}",
    ]
    message = status_message(spec)
    return "\n".join(lines) + (f"\n\n{message}" if message else "")


def github_pr(url: str) -> dict[str, Any] | None:
    """Labels and head SHA of a PR via `gh`; None (with a warning) when gh cannot answer."""
    try:
        out = subprocess.run(
            ["gh", "pr", "view", url, "--json", "labels,headRefOid"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
        data = json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        warn(f"could not read {url} with gh; skipping the {APPROVED_LABEL} check")
        return None
    return {"labels": [label["name"] for label in data["labels"]], "head": data["headRefOid"]}


def fetch_issue(linear: Linear | None, spec: Spec) -> Issue | None:
    if linear is None or not spec.linear:
        return None
    try:
        return linear.issue(spec.linear)
    except LinearError as error:
        warn(f"{spec.id}: skipping Linear: {error}")
        return None


def approval_sources(issue: Issue | None, pr: dict[str, Any] | None) -> list[str]:
    sources = []
    if issue is not None and issue.state == APPROVED:
        sources.append(f"{issue.identifier} {APPROVED} in Linear")
    if pr is not None and APPROVED_LABEL in pr["labels"]:
        sources.append(f"PR label {APPROVED_LABEL}")
    return sources


def mirror(linear: Linear, spec: Spec, issue: Issue) -> list[str]:
    """Move the issue to the spec's state and post the stage comment once; return actions."""
    actions = []
    target = linear_state(spec)
    if target and issue.state != target:
        if issue.closed:
            warn(
                f"{spec.id}: {issue.identifier} is {issue.state} in Linear but the spec is "
                f"{spec.status}; leaving the issue alone (stop the run and mark it abandoned "
                "if the captain canceled it)"
            )
            return actions
        old = issue.state
        linear.set_state(issue, target)
        actions.append(f"{issue.identifier}: {old} -> {target}")
    message = status_message(spec)
    if message and not already_said(message, [issue.description, *linear.comments(issue)]):
        linear.comment(issue, message)
        actions.append(f"{issue.identifier}: commented {message.split(':')[0]}")
    return actions


def link(
    spec: Spec,
    linear: Linear,
    root: Path = REPO,
    identifier: str | None = None,
    title: str | None = None,
) -> Issue:
    """Link the spec to an existing issue or create one; record `linear:` (and the branch)."""
    if identifier:
        issue = linear.issue(identifier)
        linear.add_label(issue)
    else:
        # Todo is where open work is discussed; Backlog means "do not act yet" to the captain.
        state = linear_state(spec) or "Todo"
        issue = linear.create_issue(
            title or str(spec.meta.get("title") or spec.id), issue_description(spec), state
        )
    text = set_field(spec.text, "linear", issue.identifier, after="pr")
    if spec.status == "proposed" and not spec.meta.get("pr"):
        # No PR yet, so the branch can still take the name that lets Linear link the PR.
        text = set_field(text, "branch", branch_name(spec.id, issue.identifier), after="linear")
    (root / spec.path).write_text(text)
    return issue


def split_request(issue: Issue) -> tuple[str, str | None]:
    """(the captain's original request, the plan) from an issue description.

    An adopted issue's marked description holds the original request verbatim between
    `ORIGINAL_HEADING` and the last `PLAN_HEADING`; an issue nobody adopted yet is all
    captain text, whose title and description are the original request.
    """
    text = issue.description
    if not text.startswith(MARKER):
        body = text.strip() or "(no description)"
        return f"**Title:** {issue.title}\n\n{body}", None
    start, plan = text.find(ORIGINAL_HEADING), text.rfind(f"\n{PLAN_HEADING}\n")
    if start < 0 or plan < start:
        raise LinearError(
            f"{issue.identifier} was written by an agent, not requested by the captain"
        )
    original = text[start + len(ORIGINAL_HEADING) : plan].strip()
    return original, text[plan + len(PLAN_HEADING) + 2 :].strip() or None


def adopt(
    linear: Linear, identifier: str, title: str | None = None, plan: str | None = None
) -> Issue:
    """Take on a captain's request: precise title, original words kept verbatim, plan below.

    Idempotent: adopting again keeps the original request and replaces only what is given.
    """
    issue = linear.issue(identifier)
    if issue.state == "Backlog":
        warn(f"{identifier} is in Backlog, which the captain uses for 'note it, do not act yet'")
    original, old_plan = split_request(issue)
    plan = (plan or old_plan or PLAN_PLACEHOLDER).strip()
    description = f"{ORIGINAL_HEADING}\n\n{original}\n\n{PLAN_HEADING}\n\n{plan}"
    linear.update_issue(
        issue,
        title=title if title and title != issue.title else None,
        description=None if marked(description) == issue.description else description,
    )
    linear.add_label(issue)
    return issue


def quote_request(issue: Issue) -> str:
    """The original request as a Markdown quote for the spec's Question section."""
    original, _ = split_request(issue)
    quoted = "\n".join(f"> {line}".rstrip() for line in original.splitlines())
    return f"Requested in [{issue.identifier}]({issue.url}):\n\n{quoted}\n"


def _linear_client(args: argparse.Namespace) -> Linear | None:
    return None if getattr(args, "no_linear", False) else Linear.from_env(warn)


def cmd_list(args: argparse.Namespace) -> int:
    specs = all_specs(REPO, branches=not args.no_branches)
    states = {} if args.no_slurm else sacct_states(sorted({j for s in specs for j in s.job_ids}))
    linear = _linear_client(args) if any(s.linear for s in specs) else None
    issues = {spec.id: fetch_issue(linear, spec) for spec in specs}
    rows = [("ID", "STATUS", "JOBS", "LINEAR", "SOURCE", "PR")]
    for spec in ordered(specs):
        issue = issues[spec.id]
        rows.append(
            (
                spec.id,
                spec.status,
                job_summary(spec, states),
                f"{spec.linear} ({issue.state})" if issue else spec.linear,
                spec.source,
                str(spec.meta.get("pr") or ""),
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip())
    for spec in specs:
        issue = issues[spec.id]
        hint = next_status(spec, states)
        if spec.status == "proposed" and approval_sources(issue, None):
            hint = "approved"
        if hint != spec.status:
            print(
                f"note: {spec.id} ({spec.source}) can move {spec.status} -> {hint}; run sync on its branch"
            )
        failed = [
            j for j in spec.job_ids if states.get(j) not in (None, "COMPLETED", *ACTIVE_STATES)
        ]
        if failed and spec.status == "running":
            print(f"warning: {spec.id} has ended jobs that did not complete: {failed}")
    return 0


def render(root: Path = REPO) -> bool:
    """Rewrite the registry block; return True when the file changed."""
    readme = root / EXPERIMENTS / "README.md"
    old = readme.read_text()
    new = replace_registry(old, render_table(worktree_specs(root)))
    if new != old:
        readme.write_text(new)
    return new != old


def cmd_render(_: argparse.Namespace) -> int:
    print(
        "updated experiments/README.md" if render() else "experiments/README.md already up to date"
    )
    return 0


def sync(
    root: Path = REPO,
    sacct: SacctFn = sacct_states,
    linear: Linear | None = None,
    github: GithubFn | None = None,
) -> list[str]:
    """Apply approval and the Slurm edges to worktree specs, mirror them to Linear, re-render.

    Linear and GitHub are only consulted when a client is passed, so library callers and
    tests stay offline unless they opt in. Returns the changes made.
    """
    specs = worktree_specs(root)
    states = sacct(sorted({j for s in specs for j in s.job_ids}))
    changes = []
    for spec in specs:
        issue = fetch_issue(linear, spec)
        text = spec.text
        if spec.status == "proposed":
            pr_url = str(spec.meta.get("pr") or "")
            pr = github(pr_url) if github and pr_url else None
            sources = approval_sources(issue, pr)
            if sources and not pr_url:
                # A plan approved before its PR exists: the run is approved once the PR
                # is open, so its head can be recorded as the commit.
                warn(f"{spec.id}: approved in Linear; open the PR, set pr:, and sync again")
            elif sources:
                text = set_status(text, "approved")
                changes.append(f"{spec.id}: proposed -> approved ({', '.join(sources)})")
                if not str(spec.meta.get("commit") or "").strip():
                    if pr is not None:
                        text = set_field(text, "commit", pr["head"])
                        changes.append(f"{spec.id}: commit {pr['head']} (approved PR head)")
                    else:
                        warn(f"{spec.id}: record the approved PR head as commit:")
        current = parse_spec(spec.path, text)
        status = next_status(current, states)
        if status != current.status:
            text = set_status(text, status)
            changes.append(f"{spec.id}: {current.status} -> {status}")
        if text != spec.text:
            (root / spec.path).write_text(text)
        if linear is not None and issue is not None:
            try:
                changes += mirror(linear, parse_spec(spec.path, text), issue)
            except LinearError as error:
                warn(f"{spec.id}: Linear update failed: {error}")
    render(root)
    return changes


def cmd_sync(args: argparse.Namespace) -> int:
    changes = sync(linear=_linear_client(args), github=None if args.no_github else github_pr)
    print("\n".join(changes) or "no status changes")
    return 0


def check(root: Path = REPO) -> list[str]:
    problems = []
    specs: dict[str, Spec] = {}
    for path in sorted((root / EXPERIMENTS).glob("*/README.md")):
        rel = str(path.relative_to(root))
        try:
            spec = parse_spec(rel, path.read_text())
        except (ValueError, yaml.YAMLError) as error:
            problems.append(f"{rel}: {error}")
            continue
        problems += [f"{rel}: {e}" for e in validate(spec)]
        if spec.id in specs:
            problems.append(f"{rel}: duplicate id {spec.id}")
        specs[spec.id] = spec
    readme = (root / EXPERIMENTS / "README.md").read_text()
    try:
        if replace_registry(readme, render_table(specs.values())) != readme:
            problems.append(
                f"{EXPERIMENTS}/README.md: registry table is stale; run devtools/experiments.py render"
            )
    except ValueError as error:
        problems.append(str(error))
    return problems


def cmd_check(_: argparse.Namespace) -> int:
    problems = check()
    print("\n".join(problems) or "experiments OK")
    return 1 if problems else 0


def new(slug: str, date: str, root: Path = REPO, title: str | None = None) -> Path:
    exp_id = f"{date}-{slug}"
    if not ID_RE.match(exp_id):
        raise ValueError(f"{exp_id!r} is not YYYY-MM-DD-slug (lowercase letters, digits, hyphens)")
    target = root / EXPERIMENTS / exp_id / "README.md"
    if target.exists():
        raise FileExistsError(target)
    text = (root / EXPERIMENTS / "TEMPLATE.md").read_text().replace("YYYY-MM-DD-slug", exp_id)
    if title:
        text = set_field(text, "title", title)
    target.parent.mkdir(parents=True)
    target.write_text(text)
    return target


def _link_and_report(spec: Spec, linear: Linear | None, **kwargs: Any) -> int:
    if linear is None:
        warn(f"{spec.id}: not linked to Linear; run `link` once a key is available")
        return 0
    try:
        issue = link(spec, linear, REPO, **kwargs)
    except LinearError as error:
        warn(f"{spec.id}: Linear link failed: {error}")
        return 1
    linked = parse_spec(spec.path, (REPO / spec.path).read_text())
    print(f"linked {spec.id} to {issue.identifier} ({issue.state}) {issue.url}")
    if linked.meta.get("branch"):
        print(f"branch: {linked.meta['branch']}")
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    linear = _linear_client(args) if (args.from_linear or args.create_linear) else None
    request = None
    title = args.title
    if args.from_linear and linear is not None:
        try:
            request = adopt(linear, args.from_linear, title=args.title, plan=_read(args.plan))
        except LinearError as error:
            warn(f"{args.from_linear}: Linear adopt failed: {error}")
            return 1
        title = request.title
    path = new(args.slug, args.date, root=REPO, title=title)
    if request is not None:
        text = path.read_text()
        heading = "## Question and hypothesis\n\n"
        path.write_text(text.replace(heading, heading + quote_request(request) + "\n", 1))
    print(path.relative_to(REPO))
    if not (args.from_linear or args.create_linear):
        return 0
    spec = parse_spec(str(path.relative_to(REPO)), path.read_text())
    return _link_and_report(
        spec, linear, identifier=args.from_linear, title=title or args.slug.replace("-", " ")
    )


def cmd_link(args: argparse.Namespace) -> int:
    path = REPO / EXPERIMENTS / args.id / "README.md"
    spec = parse_spec(str(path.relative_to(REPO)), path.read_text())
    if spec.linear:
        print(f"{spec.id} is already linked to {spec.linear}")
        return 0
    return _link_and_report(spec, _linear_client(args), identifier=args.issue)


def _read(path: str | None) -> str | None:
    return Path(path).read_text() if path else None


def _require_linear(args: argparse.Namespace) -> Linear:
    linear = _linear_client(args)
    if linear is None:
        raise SystemExit(f"{args.command} needs Linear; set $LINEAR_API_KEY")
    return linear


def cmd_adopt(args: argparse.Namespace) -> int:
    try:
        issue = adopt(_require_linear(args), args.issue, title=args.title, plan=_read(args.plan))
    except LinearError as error:
        warn(f"{args.issue}: {error}")
        return 1
    print(f"{issue.identifier}: {issue.title} ({issue.state}) {issue.url}")
    return 0


def cmd_comment(args: argparse.Namespace) -> int:
    linear = _require_linear(args)
    try:
        linear.comment(linear.issue(args.issue), _read(args.file) or args.body)
    except LinearError as error:
        warn(f"{args.issue}: {error}")
        return 1
    print(f"commented on {args.issue}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="print every experiment with live Slurm and Linear states")
    p.add_argument("--no-slurm", action="store_true", help="skip sacct")
    p.add_argument("--no-branches", action="store_true", help="only read specs in this worktree")
    p.add_argument("--no-linear", action="store_true", help="skip Linear")
    p.set_defaults(func=cmd_list)
    p = sub.add_parser(
        "sync", help="read approval, advance status from sacct, mirror to Linear, re-render"
    )
    p.add_argument("--no-linear", action="store_true", help="skip Linear")
    p.add_argument("--no-github", action="store_true", help=f"skip the {APPROVED_LABEL} check")
    p.set_defaults(func=cmd_sync)
    sub.add_parser("render", help="re-render the experiments/README.md table").set_defaults(
        func=cmd_render
    )
    sub.add_parser("check", help="validate specs and the table; exit 1 on problems").set_defaults(
        func=cmd_check
    )
    p = sub.add_parser("new", help="create experiments/<date>-<slug>/README.md from the template")
    p.add_argument("slug")
    p.add_argument("--date", default=datetime.date.today().isoformat())
    p.add_argument("--title", help="precise title for the spec and its Linear issue")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--from-linear",
        metavar="ISSUE",
        help="adopt a captain's issue (e.g. SMA-12) and prefill the spec from it",
    )
    group.add_argument("--create-linear", action="store_true", help="create the Linear issue")
    p.add_argument("--plan", metavar="FILE", help="with --from-linear: the issue's Plan section")
    p.set_defaults(func=cmd_new)
    p = sub.add_parser(
        "adopt",
        help="rewrite a captain's issue: precise title, original request verbatim, plan below",
    )
    p.add_argument("issue", help="e.g. SMA-12")
    p.add_argument("--title", help="the precise title")
    p.add_argument("--plan", metavar="FILE", help="Markdown file with the clarified plan")
    p.set_defaults(func=cmd_adopt)
    p = sub.add_parser("comment", help="post a marked comment on a Linear issue")
    p.add_argument("issue", help="e.g. SMA-12")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--body", help="comment text (Markdown)")
    group.add_argument("--file", help="Markdown file with the comment")
    p.set_defaults(func=cmd_comment)
    p = sub.add_parser("link", help="link an existing spec to a Linear issue, or create one")
    p.add_argument("id", help="experiment id (directory name)")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--issue", metavar="ISSUE", help="existing issue, e.g. SMA-12")
    group.add_argument("--create", action="store_true", help="create the issue")
    p.set_defaults(func=cmd_link)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
