"""Experiment registry: list, validate, and refresh the experiments under experiments/.

Each experiment is a directory `experiments/<id>/` whose `README.md` opens with YAML
front matter (copy `experiments/TEMPLATE.md`; the lifecycle is in
docs/experiment-workflow.md). The front matter is the machine-readable part; the
Markdown body is the human record. Each experiment also has one Linear issue (team SMA,
label `experiment`), named by the spec's `linear:` field, where the captain discusses and
approves it.

    uv run --no-sync python devtools/experiments.py list [--runner NAME]  # every experiment, live Slurm and Linear state
    uv run --no-sync python devtools/experiments.py queue [--runner NAME] [--next]  # a runner's open PRs and what to do next
    uv run --no-sync python devtools/experiments.py sync [--only SMA-12]  # read approval, advance status from sacct, mirror to Linear
    uv run --no-sync python devtools/experiments.py render       # re-render the experiments/README.md table
    uv run --no-sync python devtools/experiments.py check        # validate specs and the table
    uv run --no-sync python devtools/experiments.py adopt SMA-12 --title "<precise title>" [--plan plan.md]
    uv run --no-sync python devtools/experiments.py comment SMA-12 (--body "<text>" | --file note.md)
    uv run --no-sync python devtools/experiments.py new <slug> [--from-linear SMA-12 | --create-linear] [--runner NAME]
    uv run --no-sync python devtools/experiments.py link <id> (--issue SMA-12 | --create)
    uv run --no-sync python devtools/experiments.py wandb <id>... [--metric train/loss ...]
    uv run --no-sync python devtools/experiments.py collect <id> <arm> <dir> [--into train]

`list` also reads specs from unmerged `exp/*` branches (local and on every remote), so an
experiment that only exists on an open PR still shows up. Fetch first to see other
agents' branches. `sync` moves status forward along three edges: proposed -> approved
when the captain moved the Linear issue to Approved or labeled the PR `exp:approved`
(recording the PR head as `commit:`), approved -> running when a listed job exists, and
running -> results when every listed job COMPLETED, and one more for any runner's spec:
results -> done once its PR merged, or once a replacement PR put the results record on
origin's default branch (writing `status: done` into the worktree copy). It then
mirrors the status to the Linear issue state, posts a short comment for each new stage,
and rewrites the TL;DR block at the top of the issue description from the spec's `tldr:`
(question, answer, meaning, needs_decision), labeling the issue `needs-decision` while
`needs_decision` is set. A spec copy older than a stage comment already on the issue (a
stale checkout) is left out of the mirror instead of moving the issue back. Linear and GitHub are optional: without a key, network or `gh`, those steps are
skipped with a warning. Stdlib plus PyYAML only, so it is safe on the login node.

Each experiment has one runner, the agent that launches it once approved: the
`runner:<name>` label on its Linear issue, which the captain sets and which wins over the
spec's `runner:` field, with no runner meaning `tillicum`, the captain's own agent. `sync`
applies Slurm states and approval only to this agent's specs (`$VLM_RUNNER`, default
`tillicum`). Agents on other clusters have no Linear key and work through GitHub; the
Tillicum agent's `sync` reads their specs from their unmerged `exp/*` branches, mirrors
them to Linear, and copies the captain's Approved onto their PRs as `exp:approved`.

Every training run logs to W&B project small-vlm, grouped by experiment id
(devtools/wandb_env.sh). `wandb` uploads the offline runs under a spec's `output_root`,
names them `<id>/<arm>`, records each arm's run URL in the spec's `wandb.runs`, and with
`--metric` exports key curves into `experiments/<id>/figures/`; `sync` does the upload
and the links for this runner's running and results specs. The results comment on the
Linear issue carries the W&B links and those figures. The W&B parts need `wandb` and a
key (WANDB_API_KEY, or 1Password through devtools/op_secrets.py) and are skipped without.

`queue` is a runner's work list: its open PRs labeled `experiment` (read with `gh`),
matched to their specs on the fetched `exp/*` branches, oldest first, each with what to
do next; `queue --next` names the oldest approved PR, else the oldest one to smoke. Only a
PR carrying `exp:approved` is ever launched (docs/onboarding-external-agent.md#working-the-queue).

`collect` copies a run's small result files (evaluation JSON, captions, judge outputs,
provenance) into `experiments/<id>/results/<arm>/` so they travel with the spec through
git: text files only, gzipped above 256 KB, never checkpoints, and within a size cap per
file and per experiment that `check` also enforces.
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import gzip
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import wandb_runs
import yaml
from linear_api import (
    APPROVED,
    DECISION_COLOR,
    DECISION_LABEL,
    DECISION_VIEW,
    DEFAULT_RUNNER,
    MARKER,
    Issue,
    Linear,
    LinearError,
    issue_runner,
    marked,
    runner_label,
)

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = "experiments"
STATUSES = ("proposed", "approved", "running", "results", "done", "abandoned")
# Statuses at which the run has been launched, so code commit and jobs must be recorded.
LAUNCHED = ("running", "results", "done")
REQUIRED = ("id", "title", "status", "owner", "question")
ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
LINEAR_RE = re.compile(r"^[A-Z][A-Z0-9]*-\d+$")
# Runner and cluster names: lowercase, as in the `runner:<name>` label and docs/clusters/<name>.md.
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
CLUSTERS = "docs/clusters"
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
PR_STATUS_PREFIX = "exp:"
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
# How far along the lifecycle each status is, and the stage each sync comment announces;
# `mirror` never lets a spec copy behind the newest stage comment move the issue back.
PROGRESS = {
    "proposed": 0,
    "approved": 1,
    "running": 2,
    "results": 3,
    "done": 4,
    "abandoned": 4,
}
STAGE_COMMENT_RE = re.compile(r"(proposed|running|jobs finished|results|done|abandoned):")
COMMENT_STAGE = {"jobs finished": "results"}
# The TL;DR block `sync` keeps at the top of the Linear description: a bold heading, one
# bullet per line (Status, Question, Answer, Meaning, Needs you), the Setup table, and a
# horizontal rule that ends it (docs/experiment-workflow.md#the-tldr). `progress` and
# `eta` feed the Status line; `setup` maps each setting to its value.
# How `jobs:` kinds group for the Status line: formal runs first, then smoke, preparation
# and evaluation jobs as a qualifier. Kinds are free text (train, eval, judge, smoke-judge,
# init, cpu-assembly, ...); `job_group` maps them, and an unknown kind counts as preparation.
JOB_GROUPS = {"formal": "formal", "smoke": "smoke", "prep": "preparation", "eval": "evaluation"}
FORMAL_KINDS = ("train", "formal", "run", "resume")
EVAL_KINDS = ("eval", "judge", "score", "caption", "probe")
PLANNED_RE = re.compile(r"\s*(\d+)\s+(?:formal\s+|training\s+)?(?:jobs|runs)\b")
TLDR_FIELDS = ("question", "answer", "meaning", "needs_decision", "progress", "eta")
TLDR_SETUP = "setup"
TLDR_HEADING = "**TL;DR**"
TLDR_START_RE = re.compile(r"(?m)^\\?\*\\?\*TL;DR")
RULE_RE = re.compile(r"(?m)^ *(?:-{3,}|\*{3,}|_{3,}) *$")
# The record and PR lines `issue_description` writes under the experiment's question;
# sync refreshes them once the PR opens or the record moves to main.
HEADER_RE = re.compile(r"(?m)^Spec and record: [^\n]*(\\?\n+)PR: [^\n]*$")
WANDB_URL = "https://wandb.ai/"
# Statuses whose W&B runs `sync` refreshes, and those whose Linear comments carry them.
WANDB_REFRESH = ("running", "results")
WANDB_REPORTED = ("results", "done")
# Key-curve figures exported by `wandb --metric`; the results comment shows up to three.
FIGURE_GLOB = "wandb-*.png"
MAX_FIGURES = 3
TABLE_ORDER = ("running", "approved", "proposed", "results", "done", "abandoned")
# Where the merged record of every experiment lives: origin's default branch. A spec whose
# `results` copy is there was merged, even through a replacement PR that squashed the
# runner's branch, so `sync` marks it done.
MAIN_REFS = ("refs/remotes/origin/HEAD", "refs/remotes/origin/main")
# Small result files a runner commits under experiments/<id>/results/<arm>/ with `collect`,
# so the captain can re-check, re-judge or anchor a result without the runner's cluster.
RESULTS = "results"
RESULT_SUFFIXES = (".json", ".jsonl", ".csv", ".tsv", ".txt", ".md", ".yaml")
# Directories `collect` never enters: checkpoints, W&B run files, code copies, caches, logs.
SKIPPED_DIRS = ("checkpoint-*", "wandb", "code", "cache", "msc-cache", "logs", "incomplete")
# Files a result can be rebuilt from: the judge's prompts are the captions joined to the
# CAPEval checklist.
SKIPPED_FILES = ("prepared.jsonl",)
# Files left out when a smaller file next to them holds what results need: a judge pass's
# verdicts.jsonl has every verdict of its evaluate.jsonl without the judge's reasoning
# (40 KB instead of 8 MB), so three passes per arm fit the experiment cap.
SUPERSEDED_BY = {"evaluate.jsonl": "verdicts.jsonl"}
GZIP_OVER = 256 << 10
MAX_FILE_BYTES = 5 << 20
MAX_EXPERIMENT_BYTES = 25 << 20
# Never in git at any size: weights, optimizer, scheduler and RNG state, tensors, archives.
# Checkpoints go to Azure with devtools/checkpoint_return.py instead.
FORBIDDEN_SUFFIXES = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".pkl", ".npy", ".npz", ".h5", ".gguf"}
    | {".onnx", ".tar", ".zip", ".idx"}
)

SacctFn = Callable[[list[int]], dict[int, str]]
# Refreshes a spec's W&B runs: (spec, its text) -> (new text, changes).
WandbFn = Callable[["Spec", str], "tuple[str, list[str]]"]
# `gh pr view` for one PR URL: {"labels": [...], "head": sha, "state": "OPEN" | "MERGED" |
# "CLOSED"}, or None when unavailable.
GithubFn = Callable[[str], "dict[str, Any] | None"]
# Copies the captain's Linear approval onto a PR: (PR URL, marked comment) -> None.
MarkApprovedFn = Callable[[str, str], None]


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def my_runner() -> str:
    """The runner this agent is: `$VLM_RUNNER`, or the captain's own agent by default."""
    return os.environ.get("VLM_RUNNER", "").strip() or DEFAULT_RUNNER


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
    def runner(self) -> str:
        """The runner the spec names; an empty field means the captain's own agent."""
        return str(self.meta.get("runner") or "").strip() or DEFAULT_RUNNER

    @property
    def job_ids(self) -> list[int]:
        """Numeric (Slurm) job ids; a non-Slurm cluster's string ids are not looked up."""
        return [
            int(job["id"])
            for job in self.meta.get("jobs") or []
            if isinstance(job, dict) and isinstance(job.get("id"), int)
        ]

    @property
    def jobs(self) -> list[str]:
        """Every listed job id, Slurm or not, as text."""
        return [str(job["id"]) for job in self.meta.get("jobs") or [] if isinstance(job, dict)]

    @property
    def wandb_runs(self) -> dict[str, str]:
        """{arm: W&B run URL} from the spec's `wandb.runs`."""
        section = self.meta.get("wandb")
        runs = section.get("runs") if isinstance(section, dict) else None
        return {str(k): str(v) for k, v in runs.items() if v} if isinstance(runs, dict) else {}

    @property
    def tldr(self) -> dict[str, str]:
        """The spec's `tldr:` fields, each stripped (empty when unset)."""
        section = self.meta.get("tldr")
        section = section if isinstance(section, dict) else {}
        return {key: " ".join(str(section.get(key) or "").split()) for key in TLDR_FIELDS}

    @property
    def setup(self) -> dict[str, str]:
        """The spec's `tldr.setup` table: {setting: value}, in the spec's order."""
        section = self.meta.get("tldr")
        rows = section.get(TLDR_SETUP) if isinstance(section, dict) else None
        if not isinstance(rows, dict):
            return {}
        return {_cell(key): _cell(value) for key, value in rows.items() if _cell(value)}

    @property
    def wandb_report(self) -> str:
        section = self.meta.get("wandb")
        return str(section.get("report") or "").strip() if isinstance(section, dict) else ""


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
    """Specs that unmerged `exp/*` branches changed since forking from HEAD, newest commit per id.

    Branches are read locally and from every remote, so a runner working from a fork is
    seen once its fork is added as a remote and fetched.
    """
    refs = _git(
        root,
        "for-each-ref",
        "--format=%(committerdate:unix) %(refname)",
        "refs/heads/exp/",
        "refs/remotes/*/exp/*",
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
        isinstance(j, dict) and isinstance(j.get("id"), int | str) and str(j["id"]).strip()
        for j in jobs
    ):
        errors.append("jobs must be a list of mappings with an id (the Slurm job id)")
    for key in ("runner", "cluster"):
        value = str(meta.get(key) or "")
        if value and not NAME_RE.match(value):
            errors.append(f"{key} {value!r} must be a lowercase name like tillicum")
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
        if not str(meta.get("cluster") or "").strip():
            errors.append(f"status {spec.status} needs cluster: <the cluster the jobs ran on>")
    if spec.status in ("results", "done") and not str(meta.get("result") or "").strip():
        errors.append(f"status {spec.status} needs a one-line result")
    errors += validate_wandb(meta.get("wandb"))
    errors += validate_return_checkpoints(meta.get("return_checkpoints"))
    errors += validate_tldr(meta.get("tldr"))
    return errors


def validate_tldr(section: object) -> list[str]:
    if section is None:
        return []
    usage = (
        f"tldr must map {', '.join(TLDR_FIELDS)} to one-line text and {TLDR_SETUP} to "
        "{setting: value}"
    )
    if not isinstance(section, dict) or set(section) - {*TLDR_FIELDS, TLDR_SETUP}:
        return [usage]
    setup = section.get(TLDR_SETUP)
    texts = [v for k, v in section.items() if k != TLDR_SETUP]
    if setup is not None:
        if not isinstance(setup, dict):
            return [usage]
        texts += list(setup.values())
    if not all(value is None or isinstance(value, str | int | float) for value in texts):
        return [usage]
    return []


def validate_return_checkpoints(section: object) -> list[str]:
    if section is None:
        return []
    usage = "return_checkpoints must be {steps: [<int>, ...], optimizer: true|false}"
    if not isinstance(section, dict) or set(section) - {"steps", "optimizer"}:
        return [usage]
    steps = section.get("steps") or []
    optimizer = section.get("optimizer", False)
    if not isinstance(steps, list) or not all(
        isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in steps
    ):
        return [usage]
    if optimizer is not None and not isinstance(optimizer, bool):
        return [usage]
    return []


def validate_wandb(section: object) -> list[str]:
    if section is None:
        return []
    if not isinstance(section, dict):
        return ["wandb must be a mapping with runs: {arm: URL} and an optional report: URL"]
    errors = []
    runs = section.get("runs") or {}
    if not isinstance(runs, dict):
        errors.append("wandb.runs must map each arm to its W&B run URL")
    else:
        for arm, url in runs.items():
            if not str(url or "").startswith(WANDB_URL) or "/runs/" not in str(url):
                errors.append(
                    f"wandb.runs.{arm} must be a {WANDB_URL}<entity>/<project>/runs/<id> URL"
                )
    report = str(section.get("report") or "")
    if report and not report.startswith(WANDB_URL):
        errors.append(f"wandb.report must be a {WANDB_URL} URL")
    unknown = sorted(set(section) - {"runs", "report"})
    if unknown:
        errors.append(f"wandb has unknown keys {unknown}; use runs and report")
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
        "| Experiment | Status | Runner | Question | Linear | PR | Result |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for spec in ordered(specs):
        pr = spec.meta.get("pr")
        cells = [
            f"[{spec.id}]({spec.id}/README.md)",
            spec.status,
            spec.runner,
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
    """The Slurm-driven status for a spec, or its current status when no edge applies.

    In a spec whose jobs record kinds, smoke and preparation jobs alone neither start the
    run nor finish it: a formal run must be listed, or have moved to the Log ahead of the
    evaluation jobs that remain (`formal_runs_logged`).
    """
    seen = [states[j] for j in spec.job_ids if j in states]
    groups = grouped_jobs(spec)
    formal = spec.job_ids if groups is None else [j["id"] for j in groups["formal"]]
    if spec.status == "approved" and any(j in states for j in formal):
        return "running"
    if (
        spec.status == "running"
        and (formal or (groups is not None and formal_runs_logged(spec, groups)))
        and spec.job_ids
        and len(seen) == len(spec.job_ids)
        and all(s == "COMPLETED" for s in seen)
    ):
        return "results"
    return spec.status


def yaml_scalar(value: str) -> str:
    """`value` as a one-line YAML scalar, quoted only where plain YAML would misread it
    (a colon followed by a space in a title, a leading quote or bracket)."""
    dumped = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True, width=10_000)
    return dumped.strip().removesuffix("...").strip()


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


def set_block(text: str, key: str, value: dict[str, Any], after: str | None = None) -> str:
    """Set a top-level front matter mapping, replacing its indented lines or adding it."""
    meta_end = text.index("\n---", 3)
    head = text[:meta_end]
    dumped = yaml.safe_dump(value, sort_keys=False, default_flow_style=False, width=10_000)
    # An unset field stays `report:`, as in the template, rather than `report: null`.
    lines = [line.removesuffix(" null") for line in dumped.splitlines()]
    block = f"{key}:\n" + "".join(f"  {line}\n" for line in lines)
    existing = re.search(rf"(?m)^{key}:.*\n?(?:[ \t]+\S.*\n?)*", head + "\n")
    if existing:
        head = (head + "\n")[: existing.start()] + block + (head + "\n")[existing.end() :]
        head = head.removesuffix("\n")
    elif after and (anchor := re.search(rf"(?m)^{after}:.*$", head)):
        head = f"{head[: anchor.end()]}\n{block.rstrip()}{head[anchor.end() :]}"
    else:
        head = f"{head}\n{block.rstrip()}"
    return head + text[meta_end:]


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


def wandb_message(spec: Spec) -> str | None:
    """The W&B links for the Linear issue: the group, each arm's run, and the report."""
    runs = spec.wandb_runs
    if not runs and not spec.wandb_report:
        return None
    lines = [f"W&B: group [{spec.id}]({wandb_runs.group_url(spec.id)})"]
    lines += [f"- {arm}: {url}" for arm, url in runs.items()]
    if spec.wandb_report:
        lines.append(f"Report: {spec.wandb_report}")
    return "\n".join(lines)


def figures(root: Path, spec: Spec) -> list[Path]:
    """The key-curve PNGs `wandb --metric` exported for the spec (at most MAX_FIGURES)."""
    return sorted((root / Path(spec.path).parent / "figures").glob(FIGURE_GLOB))[:MAX_FIGURES]


def status_message(spec: Spec) -> str | None:
    """The one comment each stage leaves on the Linear issue (None: nothing to say)."""
    pr = spec.meta.get("pr")
    url = spec_url(spec)
    jobs = spec.jobs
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
        where = str(spec.meta.get("cluster") or spec.runner)
        return (
            f"running: {len(jobs)} jobs submitted on {where} ({', '.join(jobs)}) at {commit}. "
            f"Spec {url}"
        )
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


def _unlinked(text: str) -> str:
    # Linear stores a bare URL as [url](<url>); compare the link text only.
    return re.sub(r"\[([^\]]*)\]\(<?[^)>\s]*>?\)", r"\1", text)


def same_text(a: str, b: str) -> bool:
    """Whether two Markdown texts say the same once Linear's re-rendering is undone."""
    return _normalized(_unlinked(a)) == _normalized(_unlinked(b))


def already_said(message: str, texts: Iterable[str]) -> bool:
    needle = _normalized(message)
    return any(needle in _normalized(text) for text in texts)


def pr_name(spec: Spec) -> str:
    pr = str(spec.meta.get("pr") or "")
    return f"PR #{pr.rstrip('/').rsplit('/', 1)[-1]}" if "/pull/" in pr else "no PR yet"


def job_group(job: object) -> str | None:
    """Which part of the run a `jobs:` entry is, from its `kind`: formal, smoke, prep or eval.

    None when the entry gives no kind; a kind the table does not know counts as preparation
    (weight assembly, connector init, conversions), never as a formal run.
    """
    kind = str(job.get("kind") or "").strip().lower() if isinstance(job, dict) else ""
    if not kind:
        return None
    if "smoke" in kind:
        return "smoke"
    if kind.startswith(FORMAL_KINDS):
        return "formal"
    if any(word in kind for word in EVAL_KINDS):
        return "eval"
    return "prep"


def grouped_jobs(spec: Spec) -> dict[str, list[dict[str, Any]]] | None:
    """The spec's jobs by group, or None when no job records a kind (all count as runs then).

    In a spec that records kinds, an entry without one counts as a formal run.
    """
    jobs = [job for job in spec.meta.get("jobs") or [] if isinstance(job, dict)]
    if all(job_group(job) is None for job in jobs):
        return None
    groups: dict[str, list[dict[str, Any]]] = {group: [] for group in JOB_GROUPS}
    for job in jobs:
        groups[job_group(job) or "formal"].append(job)
    return groups


def formal_runs_logged(spec: Spec, groups: dict[str, list[dict[str, Any]]]) -> bool:
    """Whether a running spec moved its finished formal runs from `jobs:` to the Log.

    The template asks for superseded jobs to move to the Log, and a runner off Slurm (seed
    on merlin, SMA-22) does that with its finished trainings, leaving only the evaluation
    and judge jobs that read their checkpoints. Formal evaluation jobs without any formal
    run listed in a running spec therefore mean the formal runs are done, not unsubmitted.
    """
    return spec.status == "running" and not groups["formal"] and bool(groups["eval"])


def planned_runs(spec: Spec) -> int | None:
    """The formal run count `gpu_budget` plans ("4 jobs x 4 GPUs ..." -> 4), if it says."""
    match = PLANNED_RE.match(str(spec.meta.get("gpu_budget") or ""))
    return int(match.group(1)) if match else None


def formal_progress(
    spec: Spec, groups: dict[str, list[dict[str, Any]]], states: dict[int, str]
) -> str:
    """'formal runs 3 of 10 done, 5 running or queued (plus 4 smoke jobs)', or '0 of 4 submitted'."""
    formal = groups["formal"]
    planned = planned_runs(spec)
    seen = [
        states[job["id"]]
        for job in formal
        if isinstance(job.get("id"), int) and job["id"] in states
    ]
    if formal_runs_logged(spec, groups):
        text = f"formal runs {planned} of {planned} done" if planned else "formal runs done"
    elif not formal:
        text = (
            f"formal runs 0 of {planned} submitted" if planned else "no formal runs submitted yet"
        )
    elif not seen:
        total = f"{len(formal)} of {planned}" if planned and planned >= len(formal) else len(formal)
        text = f"formal runs {total} submitted"
    else:
        done = sum(state == "COMPLETED" for state in seen)
        active = sum(state in ACTIVE_STATES for state in seen)
        parts = [f"formal runs {done} of {len(formal)} done"]
        if active:
            parts.append(f"{active} running or queued")
        if failed := len(seen) - done - active:
            parts.append(f"{failed} failed")
        text = ", ".join(parts)
    others = [
        f"{len(groups[g])} {JOB_GROUPS[g]}" for g in JOB_GROUPS if g != "formal" and groups[g]
    ]
    if others:
        listed = others[0] if len(others) == 1 else ", ".join(others[:-1]) + f" and {others[-1]}"
        count = sum(len(groups[g]) for g in JOB_GROUPS if g != "formal")
        text += f" (plus {listed} job{'s' * (count != 1)})"
    return text


def job_progress(spec: Spec, states: dict[int, str]) -> str:
    """'3 of 8 jobs done, 4 running, 1 failed' from Slurm, or the count off Slurm."""
    seen = [states[j] for j in spec.job_ids if j in states]
    if not seen:
        return f"{len(spec.jobs)} jobs" if spec.jobs else "no jobs listed yet"
    done = sum(state == "COMPLETED" for state in seen)
    active = sum(state in ACTIVE_STATES for state in seen)
    parts = [f"{done} of {len(spec.jobs)} jobs done"]
    if active:
        parts.append(f"{active} running or queued")
    if failed := len(seen) - done - active:
        parts.append(f"{failed} failed")
    return ", ".join(parts)


def status_line(spec: Spec, states: dict[int, str] | None = None) -> str:
    """Where the experiment stands, in a phrase: stage, jobs, ETA."""
    tldr = spec.tldr
    where = str(spec.meta.get("cluster") or spec.runner)
    groups = None
    if spec.status == "proposed":
        text = (
            f"proposed, waiting for approval ({pr_name(spec)})"
            if spec.meta.get("pr")
            else "being planned (no PR yet)"
        )
    elif spec.status in ("approved", "running") and (groups := grouped_jobs(spec)):
        # Smoke and preparation jobs are not the experiment running: lead with formal runs.
        running = groups["formal"] or formal_runs_logged(spec, groups)
        stage = f"running on {where}" if running else f"approved, preparing on {where}"
        text = f"{stage}: {formal_progress(spec, groups, states or {})}"
    elif spec.status == "approved":
        text = f"approved, launching on {where}"
    elif spec.status == "running":
        text = f"running on {where}: {tldr['progress'] or job_progress(spec, states or {})}"
    elif spec.status == "results":
        text = f"results in, waiting for review ({pr_name(spec)})"
    elif spec.status == "done":
        text = "done; the record is on main"
    else:
        text = spec.status
    if tldr["progress"] and (spec.status != "running" or groups):
        text += f"; {tldr['progress']}"
    if tldr["eta"] and spec.status in ("approved", "running"):
        text += f"; ETA {tldr['eta']}"
    return text


def tldr_lines(spec: Spec, states: dict[int, str] | None = None) -> dict[str, str]:
    """The TL;DR lines: the spec's `tldr:`, with plain fallbacks for unset fields."""
    tldr = spec.tldr
    result = _cell(spec.meta.get("result"))
    finished = spec.status in ("results", "done")
    if spec.status == "abandoned":
        answer, meaning = "none; the run was stopped (the Log says why)", "none"
    elif finished:
        answer = result or "the jobs finished; the evaluation is being written up"
        meaning = "not written yet"
    else:
        answer, meaning = "not yet", "known once the results are in"
    return {
        "Status": status_line(spec, states),
        "Question": tldr["question"] or _cell(spec.meta.get("question")),
        "Answer": tldr["answer"] or answer,
        "Meaning": tldr["meaning"] or meaning,
        "Needs you": tldr["needs_decision"] or "none",
    }


def summary_block(lines: dict[str, str], setup: dict[str, str]) -> str:
    """A TL;DR block: the bullets, the Setup table when there is one, and the closing rule."""
    out = [TLDR_HEADING, ""]
    out += [f"- **{name}:** {text}" for name, text in lines.items()]
    if setup:
        out += ["", "| Setup | |", "| --- | --- |"]
        out += [f"| {_cell(name)} | {_cell(value)} |" for name, value in setup.items()]
    return "\n".join([*out, "", "---"])


def tldr_block(spec: Spec, states: dict[int, str] | None = None) -> str:
    """The TL;DR block for the top of the issue description, ending with a rule."""
    return summary_block(tldr_lines(spec, states), spec.setup)


def header_lines(spec: Spec) -> str:
    """The spec-record and PR lines under the experiment's question in the description."""
    pr = spec.meta.get("pr")
    # An unpushed proposal has no GitHub URL yet; its PR comment will carry the links.
    if pr or spec.status in ("done", "abandoned"):
        record = spec_url(spec)
    else:
        record = f"`{spec.path}` (pushed with the PR)"
    pr_text = pr or ("not open yet" if spec.status == "proposed" else "none")
    return f"Spec and record: {record}\nPR: {pr_text}"


def with_header(description: str, spec: Spec) -> str:
    """The description with its record and PR lines brought up to date, if it has them."""
    anchor = description.find(f"Experiment `{spec.id}`")
    match = HEADER_RE.search(description, anchor) if anchor >= 0 else None
    if match is None or same_text(match.group(0), header_lines(spec)):
        return description
    return description[: match.start()] + header_lines(spec) + description[match.end() :]


def with_tldr(description: str, block: str) -> str:
    """The marked description with `block` at its top, replacing any earlier TL;DR block."""
    rest = description.removeprefix(MARKER)
    start = TLDR_START_RE.search(rest)
    end = RULE_RE.search(rest, start.end()) if start else None
    if start and end:
        rest = rest[: start.start()] + rest[end.end() :]
    rest = rest.strip()
    return f"{MARKER}\n\n{block}" + (f"\n\n{rest}" if rest else "")


def tldr_of(description: str) -> str | None:
    """The TL;DR block at the top of a description, or None when it has none."""
    start = TLDR_START_RE.search(description)
    end = RULE_RE.search(description, start.end()) if start else None
    return description[start.start() : end.end()] if start and end else None


def comment_stage(text: str) -> str | None:
    """The stage a marked sync comment announces (`results: ...` -> results), else None."""
    if not text.startswith(MARKER):
        return None
    match = STAGE_COMMENT_RE.match(text.removeprefix(MARKER).lstrip())
    return COMMENT_STAGE.get(match.group(1), match.group(1)) if match else None


def stale_against(spec: Spec, comments: Iterable[str]) -> str | None:
    """The newest stage already announced on the issue when this spec copy is behind it.

    A proposal without a PR counts as before `proposed`, since the proposed comment is
    only posted once the PR exists: a checkout of main whose copy predates the branch's
    PR is behind an issue that already carries it.
    """
    stages = [stage for text in comments if (stage := comment_stage(text))]
    newest = max(stages, key=PROGRESS.__getitem__, default=None)
    progress = PROGRESS.get(spec.status, 0)
    if spec.status == "proposed" and not spec.meta.get("pr"):
        progress = -1
    return newest if newest is not None and PROGRESS[newest] > progress else None


def issue_description(spec: Spec) -> str:
    lines = [f"Experiment `{spec.id}`: {_cell(spec.meta.get('question'))}", "", header_lines(spec)]
    message = status_message(spec)
    body = "\n".join(lines) + (f"\n\n{message}" if message else "")
    return with_tldr(body, tldr_block(spec))


def github_pr(url: str) -> dict[str, Any] | None:
    """Labels and head SHA of a PR via `gh`; None (with a warning) when gh cannot answer."""
    try:
        out = subprocess.run(
            ["gh", "pr", "view", url, "--json", "labels,headRefOid,state"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
        data = json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        warn(f"could not read {url} with gh; skipping its {APPROVED_LABEL} and merge checks")
        return None
    return {
        "labels": [label["name"] for label in data["labels"]],
        "head": data["headRefOid"],
        "state": data.get("state", ""),
    }


def github_mark_approved(url: str, comment: str) -> None:
    """Label a PR `exp:approved` (dropping `exp:proposed`) and leave the comment saying why."""
    for args in (
        ["--add-label", APPROVED_LABEL],
        ["--remove-label", f"{PR_STATUS_PREFIX}proposed"],
    ):
        # Removing a label the PR does not carry may fail; only the added label matters.
        subprocess.run(
            ["gh", "pr", "edit", url, *args], capture_output=True, check=False, timeout=60
        )
    subprocess.run(
        ["gh", "pr", "comment", url, "--body", comment],
        capture_output=True,
        check=False,
        timeout=60,
    )


def approval_comment(issue: Issue, head: str) -> str:
    return marked(
        f"approved: the captain moved {issue.identifier} to {APPROVED} in Linear ({issue.url}), "
        f"which approves running this PR's head {head}. "
        f"`devtools/experiments.py sync` copied that approval here as `{APPROVED_LABEL}`; "
        "the runner records the head as `commit:` and launches it."
    )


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


def with_figures(linear: Linear, message: str, paths: list[Path]) -> str:
    """The message with its key-curve figures uploaded to Linear and embedded below it.

    The images come after the text, so `already_said` still finds the text in the
    posted comment, whose image URLs differ on every upload.
    """
    images = []
    for path in paths:
        try:
            images.append(f"![{path.stem}]({linear.upload(path)})")
        except (LinearError, OSError) as error:
            warn(f"could not upload {path.name} to Linear: {error}")
    return "\n\n".join([message, *images]) if images else message


def mirror(
    linear: Linear,
    spec: Spec,
    issue: Issue,
    root: Path = REPO,
    states: dict[int, str] | None = None,
) -> list[str]:
    """Move the issue to the spec's state, refresh its TL;DR, post the stage comment once.

    Returns the actions taken. A spec copy behind the newest stage comment on the issue
    (an old checkout, or main before the branch merged) is not mirrored at all, so it
    cannot move the issue back or re-post an older stage over a newer one. `states` (the
    Slurm states of this runner's jobs) feed the TL;DR's job counts.
    At results and done, the W&B links and the key-curve figures are posted once: below
    the stage comment when it is posted, else in a comment of their own, so links that
    change after the results comment still reach the issue without repeating it.
    """
    actions: list[str] = []
    if spec.status == "proposed" and issue.state == APPROVED:
        # Approved, but the runner has not recorded it in the spec yet; leave it Approved.
        return actions
    comments = linear.comments(issue)
    newer = stale_against(spec, comments)
    if newer is not None:
        warn(
            f"{spec.id}: this copy ({spec.source}) is {spec.status} but {issue.identifier} "
            f"already has the {newer} comment; leaving the issue alone (sync from the "
            "newest copy of the spec)"
        )
        return actions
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
    actions += mirror_tldr(linear, spec, issue, states)
    said = [issue.description, *comments]
    message = status_message(spec)
    links = wandb_message(spec) if spec.status in WANDB_REPORTED else None
    if message and not already_said(message, said):
        body = f"{message}\n\n{links}" if links else message
        linear.comment(issue, with_figures(linear, body, figures(root, spec)) if links else body)
        actions.append(f"{issue.identifier}: commented {message.split(':')[0]}")
        said.append(body)
    if links and not already_said(links, said):
        linear.comment(issue, with_figures(linear, links, figures(root, spec)))
        actions.append(f"{issue.identifier}: commented W&B links")
    return actions


def mirror_tldr(
    linear: Linear, spec: Spec, issue: Issue, states: dict[int, str] | None = None
) -> list[str]:
    """Rewrite the TL;DR block and the record and PR lines, and set `needs-decision`.

    Only an agent-written (marked) description is rewritten: the block above a captain's
    own text would mark it as the agent's, so an unadopted issue only gets the label.
    """
    actions = []
    if issue.description.startswith(MARKER):
        description = with_tldr(with_header(issue.description, spec), tldr_block(spec, states))
        if not same_text(description, issue.description):
            linear.update_issue(issue, description=description)
            actions.append(f"{issue.identifier}: TL;DR updated")
    elif issue.description.strip():
        warn(f"{spec.id}: {issue.identifier} is not adopted yet; adopt it to show the TL;DR")
    decision = spec.tldr["needs_decision"]
    if decision and DECISION_LABEL not in issue.labels:
        linear.add_label(issue, DECISION_LABEL, create=True, color=DECISION_COLOR)
        linear.ensure_label_view(DECISION_VIEW, DECISION_LABEL)
        actions.append(f"{issue.identifier}: labeled {DECISION_LABEL}")
    elif not decision and DECISION_LABEL in issue.labels:
        linear.remove_label(issue, DECISION_LABEL)
        actions.append(f"{issue.identifier}: removed {DECISION_LABEL}")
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
    label = issue_runner(issue)
    if label is None and spec.runner != DEFAULT_RUNNER:
        linear.set_runner(issue, spec.runner)
    elif label is not None and label != spec.runner:
        warn(
            f"{spec.id}: {issue.identifier} is labeled {runner_label(label)}, which wins over "
            f"the spec's runner {spec.runner}; recording {label}"
        )
    text = set_field(spec.text, "linear", issue.identifier, after="pr")
    text = set_field(text, "runner", label or spec.runner, after="owner")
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
    if block := tldr_of(issue.description):
        # The TL;DR is sync's; adopting again keeps it on top until the next sync.
        description = with_tldr(description, block)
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
    me = my_runner()
    specs = all_specs(REPO, branches=not args.no_branches)
    linear = _linear_client(args) if any(s.linear for s in specs) else None
    issues = {spec.id: fetch_issue(linear, spec) for spec in specs}
    runs = {spec.id: label_runner(issues[spec.id], spec) or spec.runner for spec in specs}
    if args.runner:
        specs = [spec for spec in specs if runs[spec.id] == args.runner]
    # Job ids are only meaningful on this runner's cluster; another cluster's may collide.
    mine = [spec for spec in specs if runs[spec.id] == me]
    states = {} if args.no_slurm else sacct_states(sorted({j for s in mine for j in s.job_ids}))
    rows = [("ID", "STATUS", "RUNNER", "JOBS", "LINEAR", "SOURCE", "PR")]
    for spec in ordered(specs):
        issue = issues[spec.id]
        jobs = (
            job_summary(spec, states)
            if runs[spec.id] == me
            else f"{len(spec.jobs)} on {spec.meta.get('cluster') or runs[spec.id]}"
        )
        rows.append(
            (
                spec.id,
                spec.status,
                runs[spec.id],
                jobs,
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
        if runs[spec.id] != me:
            if spec.status == "proposed" and approval_sources(issue, None):
                print(f"note: {spec.id} is approved for runner {runs[spec.id]}, not {me}")
            continue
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


@dataclass
class QueueEntry:
    url: str
    created: str
    state: str  # one of QUEUE_STATES
    spec: Spec


# What a runner does with each of its open experiment PRs, in the order it works them.
QUEUE_STATES = {
    "ready": f"{APPROVED_LABEL}, not started: launch it (runbook step 11)",
    "smoke": "proposed, no comment from you yet: smoke it and report on the PR (step 10)",
    "running": "jobs submitted: monitor and resume (step 12)",
    "results": "results pushed: wait for the captain's review",
    "waiting": f"waiting for {APPROVED_LABEL}: do not launch",
}


def github_experiment_prs(root: Path = REPO) -> list[dict[str, Any]] | None:
    """Every open PR labeled `experiment` (url, branch, labels, comments), or None without gh."""
    try:
        out = subprocess.run(
            ["gh", "pr", "list", "--state", "open", "--label", "experiment", "--limit", "500"]
            + ["--json", "url,headRefName,labels,createdAt,comments"],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
            cwd=root,
        ).stdout
        return json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def commented_by(pr: dict[str, Any], runner: str) -> bool:
    """Whether the runner left a marked comment (`🤖 <agent> (runner <name>)`) on the PR."""
    for comment in pr.get("comments") or []:
        first = str(comment.get("body") or "").strip().splitlines()[:1]
        if first and first[0].startswith("🤖") and f"(runner {runner})" in first[0]:
            return True
    return False


def queue_state(spec: Spec, labels: list[str], commented: bool) -> str:
    """Where a runner's experiment PR stands; only `ready` may be launched.

    Launching needs the captain's `exp:approved` on the PR itself: a spec that says
    `approved` while the PR has lost the label (approval withdrawn after a code change)
    waits like a proposal.
    """
    if spec.status == "results" or f"{PR_STATUS_PREFIX}results" in labels:
        return "results"
    if spec.status == "running" or f"{PR_STATUS_PREFIX}running" in labels or spec.jobs:
        return "running"
    if APPROVED_LABEL in labels and spec.status in ("proposed", "approved"):
        return "ready"
    if spec.status == "proposed" and not commented:
        return "smoke"
    return "waiting"


def queue(specs: Iterable[Spec], prs: Iterable[dict[str, Any]], runner: str) -> list[QueueEntry]:
    """The runner's open experiment PRs, oldest first, each matched to its newest spec.

    A PR is matched by the spec's `pr:` URL, else by its branch; PRs whose spec names
    another runner (or that have no spec yet) are left out.
    """
    specs = list(specs)
    by_url = {str(s.meta.get("pr")): s for s in specs if s.meta.get("pr")}
    # A branch spec's source is `exp/...` locally or `<remote>/exp/...` on a remote.
    by_branch = {
        s.source if s.source.startswith("exp/") else s.source.split("/", 1)[-1]: s
        for s in specs
        if s.source != "worktree"
    }
    entries = []
    for pr in prs:
        spec = by_url.get(pr["url"]) or by_branch.get(pr["headRefName"])
        if spec is None or spec.runner != runner:
            continue
        labels = [label["name"] for label in pr.get("labels") or []]
        state = queue_state(spec, labels, commented_by(pr, runner))
        entries.append(QueueEntry(pr["url"], str(pr.get("createdAt") or ""), state, spec))
    return sorted(entries, key=lambda e: (e.created, e.url))


def next_pr(entries: list[QueueEntry]) -> QueueEntry | None:
    """The PR to work on next: the oldest approved one, else the oldest one to smoke."""
    for state in ("ready", "smoke"):
        for entry in entries:
            if entry.state == state:
                return entry
    return None


def cmd_queue(args: argparse.Namespace) -> int:
    runner = args.runner or my_runner()
    if not args.no_fetch:
        fetched = _git(REPO, "fetch", "--quiet", "--all", "--prune")
        if fetched.returncode != 0:
            warn(f"git fetch failed; the specs may be stale: {fetched.stderr.strip()}")
    prs = github_experiment_prs(REPO)
    if prs is None:
        warn("could not list the open PRs with gh (gh auth status?)")
        return 2
    entries = queue(all_specs(REPO), prs, runner)
    if args.next:
        entry = next_pr(entries)
        if entry is None:
            return 1
        print(f"{entry.state} {entry.url}")
        return 0
    rows = [("PR", "STATE", "ID", "NEXT")]
    rows += [(e.url, e.state, e.spec.id, QUEUE_STATES[e.state]) for e in entries]
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row[:3], widths, strict=True)), row[3])
    if not entries:
        print(f"no open experiment PRs for runner {runner}")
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


def label_runner(issue: Issue | None, spec: Spec) -> str | None:
    """The captain's `runner:` label on the issue (None without one, or when unreadable)."""
    if issue is None:
        return None
    try:
        return issue_runner(issue)
    except LinearError as error:
        warn(f"{spec.id}: {error}")
        return None


def sync_specs(root: Path, runner: str, branches: bool) -> list[Spec]:
    """Worktree specs, with other runners' specs replaced by their newest unmerged branch copy.

    An agent on another cluster commits its spec on its `exp/*` branch, so that copy is
    the record of its status, jobs and result; this agent's own specs are the worktree's.
    A branch copy behind the worktree's (a branch squashed into main, whose main copy is
    done) is stale and stays out.
    """
    specs = {spec.id: spec for spec in worktree_specs(root)}
    if branches:
        for spec in branch_specs(root):
            here = specs.get(spec.id)
            if (
                spec.runner != runner
                and (here is None or here.runner != runner)
                and (here is None or PROGRESS.get(here.status, 0) <= PROGRESS.get(spec.status, 0))
            ):
                specs[spec.id] = spec
    return list(specs.values())


def main_status(root: Path, path: str) -> str | None:
    """The status of the spec at `path` on origin's default branch, or None when not there."""
    for ref in MAIN_REFS:
        if _git(root, "rev-parse", "--verify", "--quiet", ref).returncode != 0:
            continue
        shown = _git(root, "show", f"{ref}:{path}")
        if shown.returncode != 0:
            return None
        try:
            return parse_spec(path, shown.stdout).status
        except (ValueError, yaml.YAMLError):
            return None
    return None


def merged_record(root: Path, spec: Spec, github: GithubFn | None) -> str | None:
    """Why a `results` spec is done, or None while it is not.

    Done means its PR merged, or, when the PR closed unmerged or GitHub cannot say, that
    its `results` copy is on origin's default branch: a replacement PR (SMA-47's #64 for
    #40) squashed the runner's branch into main. An open PR is never done.
    """
    if spec.status != "results":
        return None
    pr_url = str(spec.meta.get("pr") or "")
    pr = github(pr_url) if github and pr_url else None
    state = str(pr.get("state") or "") if pr is not None else ""
    if state == "MERGED":
        return f"{pr_name(spec)} merged"
    if state == "OPEN":
        return None
    if main_status(root, spec.path) in ("results", "done"):
        return "the record is on main"
    return None


def record_merged(root: Path, github: GithubFn | None, named: set[str]) -> list[str]:
    """Mark every worktree spec whose results merged as done, whichever runner it has.

    The merge is the captain's step, and the merged record on main is no runner's branch
    any more, so `sync` writes `status: done` there (the hand commit SMA-13 to SMA-15
    needed) and the mirror then moves the issue to Done with the record on main.
    """
    changes = []
    for spec in worktree_specs(root):
        if named and not named & {spec.id, spec.linear}:
            continue
        if why := merged_record(root, spec, github):
            (root / spec.path).write_text(set_status(spec.text, "done"))
            changes.append(f"{spec.id}: results -> done ({why})")
    return changes


def sync(
    root: Path = REPO,
    sacct: SacctFn = sacct_states,
    linear: Linear | None = None,
    github: GithubFn | None = None,
    mark_approved: MarkApprovedFn | None = None,
    runner: str | None = None,
    branches: bool = False,
    wandb: WandbFn | None = None,
    only: Iterable[str] = (),
) -> list[str]:
    """Apply approval and the Slurm edges to this runner's specs, mirror all to Linear, re-render.

    First, any runner's worktree spec whose results merged moves to done (`record_merged`).

    Specs whose runner (the issue's `runner:` label, else the spec's field) is another
    agent are never advanced or rewritten here: their Slurm jobs live on another cluster,
    and their runner commits their status. With Linear, they are mirrored as recorded
    (read from their branches when `branches`), and the captain's Approved is copied onto
    their PR through `mark_approved`, which is how a runner without Linear learns of it.
    With `wandb`, this runner's running and results specs also get their offline runs
    uploaded and `wandb.runs` refreshed before the Linear comments go out.
    Linear, GitHub and W&B are only consulted when a client is passed, so library callers
    and tests stay offline unless they opt in. `only` (issue identifiers or experiment
    ids) limits the sync to those experiments; the table is still re-rendered in full.
    Returns the changes made.
    """
    me = runner or my_runner()
    named = set(only)
    changes = record_merged(root, github, named)
    specs = sync_specs(root, me, branches)
    if named:
        specs = [spec for spec in specs if named & {spec.id, spec.linear}]
    mine = [s for s in specs if s.source == "worktree" and s.runner == me]
    states = sacct(sorted({j for s in mine for j in s.job_ids}))
    for spec in specs:
        issue = fetch_issue(linear, spec)
        label = label_runner(issue, spec)
        runs = label or spec.runner
        text = spec.text
        if (
            linear is not None
            and issue is not None
            and label is None
            and spec.runner != DEFAULT_RUNNER
            and not issue.closed
        ):
            # No label means the captain's own agent, which acts on Approved issues, so an
            # issue another runner owns must carry its label before anyone approves it.
            try:
                linear.set_runner(issue, spec.runner)
                changes.append(f"{issue.identifier}: labeled {runner_label(spec.runner)}")
            except LinearError as error:
                warn(f"{spec.id}: could not label the runner: {error}")
        if spec.source != "worktree" or runs != me:
            if label and label != spec.runner:
                warn(
                    f"{spec.id}: the captain labeled {spec.linear} {runner_label(label)} but the "
                    f"spec ({spec.source}) names runner {spec.runner}; only {label} launches it"
                )
            elif spec.source == "worktree" and spec.status in ("approved", "running"):
                warn(
                    f"{spec.id}: runner {runs}, not {me}; leaving its status to its runner "
                    "(set VLM_RUNNER to your runner name)"
                )
            changes += copy_approval(spec, issue, github, mark_approved)
        else:
            if label and spec.meta.get("runner") != label:
                text = set_field(text, "runner", label, after="owner")
                changes.append(f"{spec.id}: runner {label} (Linear label)")
            text, applied = apply_approval(spec, text, issue, github, mark_approved)
            changes += applied
            current = parse_spec(spec.path, text)
            status = next_status(current, states)
            if status != current.status:
                text = set_status(text, status)
                changes.append(f"{spec.id}: {current.status} -> {status}")
            if wandb is not None and status in WANDB_REFRESH:
                text, refreshed = wandb(parse_spec(spec.path, text), text)
                changes += refreshed
            if text != spec.text:
                (root / spec.path).write_text(text)
        if linear is not None and issue is not None:
            synced = parse_spec(spec.path, text, spec.source)
            if synced.status == "results" and not (
                synced.tldr["answer"] and synced.tldr["meaning"]
            ):
                warn(
                    f"{spec.id}: fill tldr.answer and tldr.meaning so {spec.linear}'s TL;DR "
                    "says what the result means (docs/experiment-workflow.md#the-tldr)"
                )
            try:
                mine_here = spec.source == "worktree" and runs == me
                changes += mirror(linear, synced, issue, root, states if mine_here else {})
            except LinearError as error:
                warn(f"{spec.id}: Linear update failed: {error}")
    render(root)
    return changes


def copy_approval(
    spec: Spec,
    issue: Issue | None,
    github: GithubFn | None,
    mark_approved: MarkApprovedFn | None,
) -> list[str]:
    """Copy the captain's Approved in Linear onto a proposal's PR as `exp:approved`, once."""
    pr_url = str(spec.meta.get("pr") or "")
    if spec.status != "proposed" or issue is None or issue.state != APPROVED:
        return []
    if not (pr_url and github and mark_approved):
        return []
    pr = github(pr_url)
    if pr is None or APPROVED_LABEL in pr["labels"]:
        return []
    mark_approved(pr_url, approval_comment(issue, pr["head"]))
    return [f"{spec.id}: labeled the PR {APPROVED_LABEL} ({issue.identifier} {APPROVED})"]


def apply_approval(
    spec: Spec,
    text: str,
    issue: Issue | None,
    github: GithubFn | None,
    mark_approved: MarkApprovedFn | None,
) -> tuple[str, list[str]]:
    """Move this runner's approved proposal to `approved` and record the PR head as commit."""
    if spec.status != "proposed":
        return text, []
    pr_url = str(spec.meta.get("pr") or "")
    pr = github(pr_url) if github and pr_url else None
    sources = approval_sources(issue, pr)
    if not sources:
        return text, []
    if not pr_url:
        # A plan approved before its PR exists: the run is approved once the PR is open,
        # so its head can be recorded as the commit.
        warn(f"{spec.id}: approved in Linear; open the PR, set pr:, and sync again")
        return text, []
    changes = []
    if (
        pr is not None
        and mark_approved
        and issue is not None
        and APPROVED_LABEL not in pr["labels"]
    ):
        mark_approved(pr_url, approval_comment(issue, pr["head"]))
        changes.append(
            f"{spec.id}: labeled the PR {APPROVED_LABEL} ({issue.identifier} {APPROVED})"
        )
    text = set_status(text, "approved")
    changes.insert(0, f"{spec.id}: proposed -> approved ({', '.join(sources)})")
    if not str(spec.meta.get("commit") or "").strip():
        if pr is not None:
            text = set_field(text, "commit", pr["head"])
            changes.append(f"{spec.id}: commit {pr['head']} (approved PR head)")
        else:
            warn(f"{spec.id}: record the approved PR head as commit:")
    return text, changes


def wandb_tags(spec: Spec, label: str) -> list[str]:
    tags = [spec.id, f"arm:{label}", f"runner:{spec.runner}"]
    if spec.meta.get("cluster"):
        tags.append(f"cluster:{spec.meta['cluster']}")
    return tags


def refresh_wandb(
    spec: Spec,
    text: str,
    uploader: wandb_runs.Uploader,
    output_root: Path | None = None,
    upload: bool = True,
) -> tuple[str, list[str]]:
    """Upload the spec's offline runs and record every run in its W&B group in `wandb.runs`.

    Offline runs under `output_root` (default: the spec's) that the project lacks are
    uploaded with `wandb sync` once their job stopped writing them; each is then named `<id>/<arm>`, grouped by the id and
    tagged and configured like a live run (devtools/wandb_env.sh). Runs already in the
    project are only renamed when their name or group differs. Returns the new text and
    the changes.
    """
    changes = []
    root = output_root or Path(str(spec.meta.get("output_root") or ""))
    if upload and str(root) not in ("", ".") and root.is_dir():
        found = [wandb_runs.read_offline_run(path) for path in wandb_runs.find_offline_runs(root)]
        for run in wandb_runs.label_runs(found, root, spec.meta.get("jobs") or []):
            if run.active():
                changes.append(f"{spec.id}: {run.label} ({run.run_id}) is still being written")
                continue
            if not uploader.exists(run.run_id):
                uploader.sync(run)
                changes.append(f"{spec.id}: uploaded {run.label} ({run.run_id}) from {run.path}")
            config = {
                "vlm/experiment": spec.id,
                "vlm/arm": run.label,
                "vlm/cluster": str(spec.meta.get("cluster") or ""),
                "vlm/runner": spec.runner,
                "vlm/git_commit": str(spec.meta.get("commit") or ""),
                "vlm/slurm_job_id": run.job_id,
                "vlm/offline_dir": str(run.path),
            }
            name = f"{spec.id}/{run.label}"
            if uploader.annotate(run.run_id, name, spec.id, wandb_tags(spec, run.label), config):
                changes.append(f"{spec.id}: named {run.run_id} {name}")
    prefix = f"{spec.id}/"
    found_runs = {
        name.removeprefix(prefix): url for name, url in uploader.group_runs(spec.id).items()
    }
    runs = {**spec.wandb_runs, **found_runs}
    if runs != spec.wandb_runs:
        section = {"runs": runs, "report": spec.wandb_report or None}
        text = set_block(text, "wandb", section, after="result")
        added = sorted(set(runs) - set(spec.wandb_runs))
        changes.append(f"{spec.id}: wandb.runs now lists {len(runs)} runs (+{len(added)})")
    return text, changes


def wandb_uploader() -> wandb_runs.Uploader | None:
    """A W&B client with the key from the environment or 1Password, or None (with a warning)."""
    import op_secrets

    op_secrets.load_secrets(["WANDB_API_KEY"], warn=warn)
    netrc = Path("~/.netrc").expanduser()
    has_netrc = netrc.is_file() and "api.wandb.ai" in netrc.read_text(errors="ignore")
    if not os.environ.get("WANDB_API_KEY") and not has_netrc:
        warn("no WANDB_API_KEY (environment or 1Password); skipping W&B")
        return None
    try:
        return wandb_runs.Uploader.from_env()
    except Exception as error:  # an import or login failure must not stop the Linear sync
        warn(f"W&B unavailable ({type(error).__name__}: {error}); skipping W&B")
        return None


def wandb_refresher() -> WandbFn:
    """`sync`'s W&B step; the client (1Password, the wandb import) is made on first use."""
    clients: list[wandb_runs.Uploader | None] = []

    def refresh(spec: Spec, text: str) -> tuple[str, list[str]]:
        if not clients:
            clients.append(wandb_uploader())
        uploader = clients[0]
        if uploader is None:
            return text, []
        try:
            return refresh_wandb(spec, text, uploader)
        except Exception as error:  # W&B being down must not stop the Slurm and Linear sync
            warn(f"{spec.id}: W&B refresh failed: {type(error).__name__}: {error}")
            return text, []

    return refresh


def plotted_runs(runs: dict[str, str], arms: list[str], join_parts: bool) -> dict[str, str]:
    """The runs to plot, in the order `arms` names them (every run when it names none).

    With `join_parts`, an arm also brings its `<arm>-part<n>` segments, kept in time order.
    """
    if not arms:
        return runs

    def arm_of(label: str) -> str:
        return re.sub(r"-part\d+$", "", label) if join_parts else label

    picked = [(label, url) for label, url in runs.items() if arm_of(label) in arms]
    return dict(sorted(picked, key=lambda item: arms.index(arm_of(item[0]))))


def cmd_wandb(args: argparse.Namespace) -> int:
    uploader = wandb_uploader()
    if uploader is None:
        return 1
    status = 0
    for exp_id in args.ids:
        path = REPO / EXPERIMENTS / exp_id / "README.md"
        if not path.exists():
            warn(f"no spec {path.relative_to(REPO)}")
            status = 1
            continue
        spec = parse_spec(str(path.relative_to(REPO)), path.read_text())
        root = Path(args.root) if args.root else None
        text, changes = refresh_wandb(spec, spec.text, uploader, root, upload=not args.no_upload)
        if text != spec.text:
            path.write_text(text)
        spec = parse_spec(spec.path, text)
        if args.metric:
            runs = plotted_runs(spec.wandb_runs, args.arm, args.join_parts)
            out = path.parent / "figures"
            curves = wandb_runs.export_curves(
                uploader, runs, args.metric, out, join_parts=args.join_parts
            )
            for figure in curves:
                changes.append(f"{exp_id}: wrote {figure.relative_to(REPO)}")
        print("\n".join(changes) or f"{exp_id}: W&B up to date")
    render()
    return status


def cmd_sync(args: argparse.Namespace) -> int:
    linear = _linear_client(args)
    changes = sync(
        linear=linear,
        github=None if args.no_github else github_pr,
        mark_approved=None if args.no_github else github_mark_approved,
        # Only the agent with Linear mirrors other runners' branches there.
        branches=linear is not None and not args.no_branches,
        wandb=None if args.no_wandb else wandb_refresher(),
        only=args.only,
    )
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
        cluster = str(spec.meta.get("cluster") or "")
        if cluster and not (root / CLUSTERS / f"{cluster}.md").exists():
            problems.append(f"{rel}: cluster {cluster!r} has no profile {CLUSTERS}/{cluster}.md")
        if spec.id in specs:
            problems.append(f"{rel}: duplicate id {spec.id}")
        specs[spec.id] = spec
        problems += [f"{rel}: {e}" for e in stored_problems(path.parent)]
    readme = (root / EXPERIMENTS / "README.md").read_text()
    try:
        if replace_registry(readme, render_table(specs.values())) != readme:
            problems.append(
                f"{EXPERIMENTS}/README.md: registry table is stale; run devtools/experiments.py render"
            )
    except ValueError as error:
        problems.append(str(error))
    return problems


def stored_problems(directory: Path) -> list[str]:
    """Files in an experiment directory that must not be in git, or exceed the size caps."""
    problems = []
    total = 0
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = path.relative_to(directory)
        size = path.stat().st_size
        total += size
        if FORBIDDEN_SUFFIXES & set(path.suffixes):
            problems.append(f"{rel} is a checkpoint or binary file, which never goes in git")
        elif size > MAX_FILE_BYTES:
            problems.append(f"{rel} is {size} bytes, over the {MAX_FILE_BYTES}-byte file cap")
    if total > MAX_EXPERIMENT_BYTES:
        problems.append(f"{total} bytes in all, over the {MAX_EXPERIMENT_BYTES}-byte cap")
    return problems


def result_files(source: Path) -> list[Path]:
    """The small text files under a run or evaluation directory that `collect` keeps."""
    found = []
    for directory, dirnames, filenames in os.walk(source):
        dirnames[:] = sorted(
            d for d in dirnames if not any(fnmatch.fnmatch(d, p) for p in SKIPPED_DIRS)
        )
        for name in sorted(filenames):
            path = Path(directory, name)
            if (
                path.suffix in RESULT_SUFFIXES
                and name not in SKIPPED_FILES
                and not (name in SUPERSEDED_BY and Path(directory, SUPERSEDED_BY[name]).is_file())
                and path.is_file()
                and not path.is_symlink()
            ):
                found.append(path)
    return found


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect(root: Path, exp_id: str, arm: str, source: Path, into: str = "") -> list[str]:
    """Copy `source`'s result files into experiments/<exp_id>/results/<arm>/[<into>/].

    Files above GZIP_OVER are stored gzipped (`<name>.gz`, reproducible bytes), and
    `collected.json` records the source directory and each original file's sha256 and
    size. Nothing is written when a file or the experiment would exceed its cap.
    """
    if not NAME_RE.match(arm) or (into and not NAME_RE.match(into)):
        raise ValueError("arm and --into must be lowercase names like control or train")
    experiment = root / EXPERIMENTS / exp_id
    if not (experiment / "README.md").is_file():
        raise FileNotFoundError(f"no spec {experiment / 'README.md'}")
    if not source.is_dir():
        raise FileNotFoundError(f"{source} is not a directory")
    dest = experiment / RESULTS / arm / into if into else experiment / RESULTS / arm
    stored: dict[Path, bytes] = {}
    record: dict[str, dict[str, Any]] = {}
    for path in result_files(source):
        data = path.read_bytes()
        name = str(path.relative_to(source))
        record_entry = {"sha256": _sha256(data), "bytes": len(data)}
        if len(data) > GZIP_OVER:
            data = gzip.compress(data, mtime=0)
            name += ".gz"
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(
                f"{path} is {len(data)} bytes stored, over the {MAX_FILE_BYTES}-byte cap; "
                "leave it on the cluster and say where in the Results"
            )
        stored[dest / name] = data
        record[name] = record_entry
    if not stored:
        raise ValueError(f"no result files ({', '.join(RESULT_SUFFIXES)}) under {source}")
    manifest = {
        "source": str(source.resolve()),
        "host": socket.gethostname(),
        "collected": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "files": record,
    }
    stored[dest / "collected.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    kept = sum(p.stat().st_size for p in experiment.rglob("*") if p.is_file() and p not in stored)
    total = kept + sum(len(data) for data in stored.values())
    if total > MAX_EXPERIMENT_BYTES:
        raise ValueError(
            f"{exp_id} would hold {total} bytes, over the {MAX_EXPERIMENT_BYTES}-byte cap; "
            "collect fewer files"
        )
    for target, data in stored.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return [str(target.relative_to(root)) for target in stored]


def cmd_collect(args: argparse.Namespace) -> int:
    try:
        written = collect(REPO, args.id, args.arm, Path(args.dir), args.into or "")
    except (ValueError, FileNotFoundError) as error:
        warn(str(error))
        return 1
    print("\n".join(written))
    print(f"commit them: git add {EXPERIMENTS}/{args.id}/{RESULTS}")
    return 0


def cmd_check(_: argparse.Namespace) -> int:
    problems = check()
    print("\n".join(problems) or "experiments OK")
    return 1 if problems else 0


def new(
    slug: str, date: str, root: Path = REPO, title: str | None = None, runner: str | None = None
) -> Path:
    exp_id = f"{date}-{slug}"
    if not ID_RE.match(exp_id):
        raise ValueError(f"{exp_id!r} is not YYYY-MM-DD-slug (lowercase letters, digits, hyphens)")
    target = root / EXPERIMENTS / exp_id / "README.md"
    if target.exists():
        raise FileExistsError(target)
    text = (root / EXPERIMENTS / "TEMPLATE.md").read_text().replace("YYYY-MM-DD-slug", exp_id)
    if title:
        text = set_field(text, "title", yaml_scalar(title))
    if runner:
        if not NAME_RE.match(runner):
            raise ValueError(f"runner {runner!r} must be a lowercase name like tillicum")
        text = set_field(text, "runner", runner, after="owner")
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
    runner = args.runner or my_runner()
    if request is not None:
        try:
            label = issue_runner(request)
        except LinearError as error:
            warn(str(error))
            return 1
        if label and args.runner and label != args.runner:
            warn(f"{request.identifier} is labeled {runner_label(label)}; the captain's label wins")
            return 1
        # An issue without a runner label belongs to the captain's own agent.
        runner = label or args.runner or DEFAULT_RUNNER
    path = new(args.slug, args.date, root=REPO, title=title, runner=runner)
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
    p.add_argument("--runner", metavar="NAME", help="only experiments this runner launches")
    p.set_defaults(func=cmd_list)
    p = sub.add_parser(
        "queue",
        help="a runner's open experiment PRs, oldest first, with what to do with each",
    )
    p.add_argument("--runner", metavar="NAME", help="default: $VLM_RUNNER, else tillicum")
    p.add_argument(
        "--next",
        action="store_true",
        help="print '<state> <PR URL>' of the oldest approved PR, else the oldest to smoke; "
        "exit 1 when there is none",
    )
    p.add_argument("--no-fetch", action="store_true", help="do not git fetch the branches first")
    p.set_defaults(func=cmd_queue)
    p = sub.add_parser(
        "sync", help="read approval, advance status from sacct, mirror to Linear, re-render"
    )
    p.add_argument("--no-linear", action="store_true", help="skip Linear")
    p.add_argument(
        "--no-github",
        action="store_true",
        help=f"skip reading and copying {APPROVED_LABEL} and reading whether results PRs merged",
    )
    p.add_argument(
        "--no-branches",
        action="store_true",
        help="do not mirror other runners' specs from their exp/* branches",
    )
    p.add_argument(
        "--no-wandb", action="store_true", help="skip uploading offline runs and W&B links"
    )
    p.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="ISSUE",
        help="only sync this experiment (Linear issue like SMA-12, or experiment id; repeat)",
    )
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
    p.add_argument(
        "--runner",
        metavar="NAME",
        help="who launches it once approved (default: with --from-linear the issue's runner: "
        "label, none meaning tillicum; otherwise $VLM_RUNNER, else tillicum)",
    )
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
    p = sub.add_parser(
        "wandb",
        help="upload offline W&B runs, record wandb.runs, and export key curves",
    )
    p.add_argument("ids", nargs="+", metavar="ID", help="experiment ids (directory names)")
    p.add_argument(
        "--metric",
        action="append",
        default=[],
        help="export this metric's curve across arms to figures/wandb-<metric>.png (repeat, 1-3)",
    )
    p.add_argument("--arm", action="append", default=[], help="only plot these arms (repeat)")
    p.add_argument(
        "--join-parts",
        action="store_true",
        help="draw <arm>-part<n> runs (resumed segments) as one line with <arm>",
    )
    p.add_argument("--root", help="search this directory instead of the spec's output_root")
    p.add_argument("--no-upload", action="store_true", help="only refresh links from the W&B group")
    p.set_defaults(func=cmd_wandb)
    p = sub.add_parser(
        "collect",
        help="copy a run's small result files into experiments/<id>/results/<arm>/ for git",
    )
    p.add_argument("id", help="experiment id (directory name)")
    p.add_argument("arm", help="the arm, as in the spec's jobs: list")
    p.add_argument("dir", help="the evaluation or run output directory to collect from")
    p.add_argument("--into", help="subdirectory under results/<arm>/, e.g. train")
    p.set_defaults(func=cmd_collect)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
