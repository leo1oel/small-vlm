"""Experiment registry: list, validate, and refresh the experiments under experiments/.

Each experiment is a directory `experiments/<id>/` whose `README.md` opens with YAML
front matter (copy `experiments/TEMPLATE.md`; the lifecycle is in
docs/experiment-workflow.md). The front matter is the machine-readable part; the
Markdown body is the human record.

    uv run --no-sync python devtools/experiments.py list         # every experiment, live Slurm state
    uv run --no-sync python devtools/experiments.py sync         # advance status from sacct, re-render
    uv run --no-sync python devtools/experiments.py render       # re-render the experiments/README.md table
    uv run --no-sync python devtools/experiments.py check        # validate specs and the table
    uv run --no-sync python devtools/experiments.py new <slug>   # start experiments/<date>-<slug>/

`list` also reads specs from unmerged `exp/*` branches (local and `origin/`), so an
experiment that only exists on an open PR still shows up. Fetch first to see other
agents' branches. `sync` only moves status forward along the two Slurm-driven edges
(approved -> running when a listed job exists, running -> results when every listed
job COMPLETED); the human-gated edges (proposed -> approved, results -> done) are
never automatic. Stdlib plus PyYAML only, so it is safe on the login node.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = "experiments"
STATUSES = ("proposed", "approved", "running", "results", "done", "abandoned")
# Statuses at which the run has been launched, so code commit and jobs must be recorded.
LAUNCHED = ("running", "results", "done")
REQUIRED = ("id", "title", "status", "owner", "question")
ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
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
    lines = ["| Experiment | Status | Question | PR | Result |", "| --- | --- | --- | --- | --- |"]
    for spec in ordered(specs):
        pr = spec.meta.get("pr")
        cells = [
            f"[{spec.id}]({spec.id}/README.md)",
            spec.status,
            _cell(spec.meta.get("question")),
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


def set_status(text: str, status: str) -> str:
    meta_end = text.index("\n---", 3)
    head = re.sub(r"(?m)^status:.*$", f"status: {status}", text[:meta_end], count=1)
    return head + text[meta_end:]


def job_summary(spec: Spec, states: dict[int, str]) -> str:
    counts: dict[str, int] = {}
    for job in spec.job_ids:
        state = states.get(job, "?")
        counts[state] = counts.get(state, 0) + 1
    return ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "-"


def cmd_list(args: argparse.Namespace) -> int:
    specs = all_specs(REPO, branches=not args.no_branches)
    states = {} if args.no_slurm else sacct_states(sorted({j for s in specs for j in s.job_ids}))
    rows = [("ID", "STATUS", "JOBS", "SOURCE", "PR")]
    for spec in ordered(specs):
        rows.append(
            (
                spec.id,
                spec.status,
                job_summary(spec, states),
                spec.source,
                str(spec.meta.get("pr") or ""),
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip())
    for spec in specs:
        hint = next_status(spec, states)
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


def sync(root: Path = REPO, sacct: SacctFn = sacct_states) -> list[str]:
    """Apply the Slurm-driven status edges to worktree specs; return the changes made."""
    specs = worktree_specs(root)
    states = sacct(sorted({j for s in specs for j in s.job_ids}))
    changes = []
    for spec in specs:
        status = next_status(spec, states)
        if status != spec.status:
            (root / spec.path).write_text(set_status(spec.text, status))
            changes.append(f"{spec.id}: {spec.status} -> {status}")
    render(root)
    return changes


def cmd_sync(_: argparse.Namespace) -> int:
    changes = sync()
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


def new(slug: str, date: str, root: Path = REPO) -> Path:
    exp_id = f"{date}-{slug}"
    if not ID_RE.match(exp_id):
        raise ValueError(f"{exp_id!r} is not YYYY-MM-DD-slug (lowercase letters, digits, hyphens)")
    target = root / EXPERIMENTS / exp_id / "README.md"
    if target.exists():
        raise FileExistsError(target)
    template = (root / EXPERIMENTS / "TEMPLATE.md").read_text()
    target.parent.mkdir(parents=True)
    target.write_text(template.replace("YYYY-MM-DD-slug", exp_id))
    return target


def cmd_new(args: argparse.Namespace) -> int:
    print(new(args.slug, args.date).relative_to(REPO))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="print every experiment with live Slurm job states")
    p.add_argument("--no-slurm", action="store_true", help="skip sacct")
    p.add_argument("--no-branches", action="store_true", help="only read specs in this worktree")
    p.set_defaults(func=cmd_list)
    sub.add_parser("sync", help="advance status from sacct and re-render the table").set_defaults(
        func=cmd_sync
    )
    sub.add_parser("render", help="re-render the experiments/README.md table").set_defaults(
        func=cmd_render
    )
    sub.add_parser("check", help="validate specs and the table; exit 1 on problems").set_defaults(
        func=cmd_check
    )
    p = sub.add_parser("new", help="create experiments/<date>-<slug>/README.md from the template")
    p.add_argument("slug")
    p.add_argument("--date", default=datetime.date.today().isoformat())
    p.set_defaults(func=cmd_new)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
