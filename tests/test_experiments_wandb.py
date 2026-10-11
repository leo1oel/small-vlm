"""Tests for the W&B side of the experiment record (devtools/wandb_runs.py, the `wandb`
section of specs in devtools/experiments.py, and vlm.train.run_metadata).

W&B is replaced by `FakeUploader`, an in-memory project; offline runs are real `.wandb`
files written with wandb's own record format, so the reader is tested against it.
"""

import importlib.util
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

_DEVTOOLS = Path(__file__).resolve().parents[1] / "devtools"
_SPEC = importlib.util.spec_from_file_location("devtools_experiments", _DEVTOOLS / "experiments.py")
assert _SPEC is not None and _SPEC.loader is not None
experiments = sys.modules.get(_SPEC.name) or importlib.util.module_from_spec(_SPEC)
if _SPEC.name not in sys.modules:
    sys.modules[_SPEC.name] = experiments
    _SPEC.loader.exec_module(experiments)
wandb_runs = sys.modules["wandb_runs"]

ENTITY = "leonardo666-tsinghua-university"
README = "# Experiments\n\n<!-- registry:start -->\n<!-- registry:end -->\n"


def _url(run_id: str) -> str:
    return f"https://wandb.ai/{ENTITY}/small-vlm/runs/{run_id}"


def write_offline_run(parent: Path, stamp: str, run_id: str, name: str, job: str) -> Path:
    """An offline run directory as `wandb` leaves it, with a run and an environment record."""
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore

    path = parent / "wandb" / f"offline-run-{stamp}-{run_id}"
    path.mkdir(parents=True)
    store = datastore.DataStore()
    store.open_for_write(str(path / f"run-{run_id}.wandb"))
    run = pb.Record()
    run.run.run_id = run_id
    run.run.display_name = name
    store.write(run)
    environment = pb.Record()
    environment.environment.slurm["job_id"] = job
    store.write(environment)
    store.close()
    # A finished run: its data stopped changing well before now.
    stale = time.time() - 2 * wandb_runs.ACTIVE_WINDOW_S
    os.utime(path / f"run-{run_id}.wandb", (stale, stale))
    return path


class FakeUploader:
    """An in-memory W&B project with the `wandb_runs.Uploader` interface."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.synced: list[str] = []
        self.points: dict[tuple[str, str], list[tuple[float, float]]] = {}

    def exists(self, run_id: str) -> bool:
        return run_id in self.runs

    def sync(self, run: Any) -> None:
        self.synced.append(run.run_id)
        self.runs[run.run_id] = {"name": run.name, "group": "", "tags": set(), "config": {}}

    def annotate(self, run_id: str, name: str, group: str, tags: Any, config: Any) -> bool:
        run = self.runs[run_id]
        new = {
            "name": name,
            "group": group,
            "tags": run["tags"] | set(tags),
            "config": {**run["config"], **config},
        }
        changed = new != run
        run.update(new)
        return changed

    def group_runs(self, group: str) -> dict[str, str]:
        return {r["name"]: _url(i) for i, r in self.runs.items() if r["group"] == group}

    def history(self, run_id: str, metric: str) -> list[tuple[float, float]]:
        return self.points.get((run_id, metric), [])


def _spec(tmp_path: Path, output_root: Path, extra: str = "") -> Any:
    text = (
        "---\nid: 2026-10-11-demo\ntitle: Demo\nstatus: running\nowner: test\n"
        "question: Does it log?\ncommit: abc1234\ncluster: tillicum\n"
        f"output_root: {output_root}\n"
        "jobs:\n  - {id: 101, arm: baseline, kind: train}\n  - {id: 102, arm: baseline, kind: eval}\n"
        f"result:\n{extra}---\n\n# Demo\n"
    )
    root = tmp_path / "repo"
    (root / "experiments" / "2026-10-11-demo").mkdir(parents=True)
    (root / "experiments" / "README.md").write_text(README)
    path = root / "experiments" / "2026-10-11-demo" / "README.md"
    path.write_text(text)
    return experiments.parse_spec("experiments/2026-10-11-demo/README.md", text)


# --- offline runs --------------------------------------------------------------------------


def test_offline_runs_are_found_read_and_labeled_by_arm(tmp_path):
    out = tmp_path / "out"
    write_offline_run(out / "baseline", "20261010_065408", "aaaa1111", "read-shock-baseline", "100")
    write_offline_run(out / "baseline", "20261010_105943", "bbbb2222", "read-shock-baseline", "101")
    write_offline_run(out / "ramp" / "smoke", "20261010_010000", "cccc3333", "ramp-smoke", "77")
    (out / "baseline" / "checkpoint-10" / "wandb" / "offline-run-x-dddd").mkdir(parents=True)
    paths = wandb_runs.find_offline_runs(out)
    assert [p.name.rsplit("-", 1)[1] for p in paths] == ["cccc3333", "aaaa1111", "bbbb2222"]
    runs = [wandb_runs.read_offline_run(p) for p in paths]
    assert (runs[1].run_id, runs[1].name, runs[1].job_id) == (
        "aaaa1111",
        "read-shock-baseline",
        "100",
    )
    jobs = [{"id": 101, "arm": "baseline", "kind": "train"}]
    labels = {r.run_id: r.label for r in wandb_runs.label_runs(runs, out, jobs)}
    # The listed job keeps the plain arm; the crashed earlier segment becomes part1.
    assert labels == {
        "aaaa1111": "baseline-part1",
        "bbbb2222": "baseline",
        "cccc3333": "ramp-smoke",
    }


def test_labels_use_the_job_kind_and_fall_back_to_the_recorded_name(tmp_path):
    runs = [
        wandb_runs.OfflineRun(
            path=tmp_path / "wandb" / "offline-run-1-a", run_id="a", name="n-a", job_id="5"
        ),
        wandb_runs.OfflineRun(
            path=tmp_path / "wandb" / "offline-run-2-b", run_id="b", name="n-b", job_id="6"
        ),
        wandb_runs.OfflineRun(
            path=tmp_path / "wandb" / "offline-run-3-c", run_id="c", name="n-b", job_id="7"
        ),
    ]
    jobs = [{"id": 5, "arm": "default-levers", "kind": "resume-150"}]
    labels = [r.label for r in wandb_runs.label_runs(runs, tmp_path, jobs)]
    assert labels == ["default-levers/resume-150", "n-b", "n-b-part2"]


def test_refresh_uploads_names_and_links_runs_once(tmp_path):
    out = tmp_path / "out"
    write_offline_run(out / "a", "20261010_000001", "aaaa1111", "old-name", "101")
    write_offline_run(out / "b", "20261010_000002", "bbbb2222", "other", "999")
    spec = _spec(tmp_path, out)
    uploader = FakeUploader()
    text, changes = experiments.refresh_wandb(spec, spec.text, uploader)
    assert uploader.synced == ["aaaa1111", "bbbb2222"]
    run = uploader.runs["aaaa1111"]
    assert run["name"] == "2026-10-11-demo/baseline" and run["group"] == "2026-10-11-demo"
    assert run["tags"] == {"2026-10-11-demo", "arm:baseline", "runner:tillicum", "cluster:tillicum"}
    assert run["config"]["vlm/git_commit"] == "abc1234"
    assert run["config"]["vlm/slurm_job_id"] == "101"
    linked = experiments.parse_spec(spec.path, text)
    assert linked.wandb_runs == {"baseline": _url("aaaa1111"), "b": _url("bbbb2222")}
    assert experiments.validate(linked) == []
    assert "\n  report:\n" in text  # an unset report stays as in the template
    assert any("uploaded baseline" in c for c in changes)
    # A second refresh uploads nothing and changes nothing.
    again, changes = experiments.refresh_wandb(linked, text, uploader)
    assert (again, changes, uploader.synced) == (text, [], ["aaaa1111", "bbbb2222"])


def test_refresh_leaves_a_run_its_job_is_still_writing(tmp_path):
    out = tmp_path / "out"
    path = write_offline_run(out, "20261010_000001", "aaaa1111", "live", "101")
    os.utime(path / "run-aaaa1111.wandb")  # written just now
    spec = _spec(tmp_path, out)
    uploader = FakeUploader()
    text, changes = experiments.refresh_wandb(spec, spec.text, uploader)
    assert uploader.synced == [] and text == spec.text
    assert changes == ["2026-10-11-demo: baseline (aaaa1111) is still being written"]


def test_refresh_keeps_runs_and_report_already_recorded(tmp_path):
    extra = (
        "wandb:\n  runs:\n    old: https://wandb.ai/e/p/runs/old1\n"
        "  report: https://wandb.ai/e/p/reports/r\n"
    )
    spec = _spec(tmp_path, tmp_path / "absent", extra)
    uploader = FakeUploader()
    uploader.runs["x"] = {
        "name": "2026-10-11-demo/new",
        "group": "2026-10-11-demo",
        "tags": set(),
        "config": {},
    }
    text, _ = experiments.refresh_wandb(spec, spec.text, uploader)
    linked = experiments.parse_spec(spec.path, text)
    assert linked.wandb_runs == {"old": "https://wandb.ai/e/p/runs/old1", "new": _url("x")}
    assert linked.wandb_report == "https://wandb.ai/e/p/reports/r"
    assert text.count("wandb:") == 1 and text.index("wandb:") > text.index("result:")


def test_sync_refreshes_wandb_for_this_runners_running_specs(tmp_path):
    _spec(tmp_path, tmp_path / "absent")
    root = tmp_path / "repo"
    calls = []

    def refresh(s: Any, text: str) -> tuple[str, list[str]]:
        calls.append(s.status)
        return text, []

    experiments.sync(root, sacct=lambda ids: {101: "RUNNING", 102: "RUNNING"}, wandb=refresh)
    assert calls == ["running"]


# --- the spec's wandb section --------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "problem"),
    [
        ("wandb: https://wandb.ai/x", "must be a mapping"),
        ("wandb:\n  runs:\n    a: https://example.com/runs/1", "wandb.runs.a must be"),
        ("wandb:\n  runs: {}\n  report: http://wandb.ai/r", "wandb.report must be"),
        ("wandb:\n  runs: {}\n  url: x", "unknown keys"),
    ],
)
def test_bad_wandb_sections_are_reported(section, problem):
    text = f"---\nid: 2026-10-11-demo\ntitle: t\nstatus: proposed\nowner: o\nquestion: q\n{section}\n---\n"
    spec = experiments.parse_spec("experiments/2026-10-11-demo/README.md", text)
    assert any(problem in error for error in experiments.validate(spec))


def test_the_template_has_an_empty_valid_wandb_section():
    template = (_DEVTOOLS.parent / "experiments" / "TEMPLATE.md").read_text()
    meta, _ = experiments.split_front_matter(template)
    assert meta["wandb"] == {"runs": {}, "report": None}
    assert experiments.validate_wandb(meta["wandb"]) == []


def test_wandb_message_lists_group_runs_and_report():
    text = (
        "---\nid: 2026-10-11-demo\ntitle: t\nstatus: results\nowner: o\nquestion: q\n"
        "wandb:\n  runs:\n    ce: https://wandb.ai/e/p/runs/1\n  report: https://wandb.ai/e/p/reports/r\n---\n"
    )
    spec = experiments.parse_spec("experiments/2026-10-11-demo/README.md", text)
    message = experiments.wandb_message(spec)
    assert message is not None
    assert message.splitlines() == [
        f"W&B: group [2026-10-11-demo](https://wandb.ai/{ENTITY}/small-vlm/groups/2026-10-11-demo/workspace)",
        "- ce: https://wandb.ai/e/p/runs/1",
        "Report: https://wandb.ai/e/p/reports/r",
    ]


def test_plotted_runs_follow_the_given_arm_order_and_join_parts():
    runs = {"b-part1": "u1", "a": "u2", "b": "u3", "c": "u4"}
    assert list(experiments.plotted_runs(runs, ["b", "a"], join_parts=True)) == [
        "b-part1",
        "b",
        "a",
    ]
    assert list(experiments.plotted_runs(runs, ["b", "a"], join_parts=False)) == ["b", "a"]
    assert experiments.plotted_runs(runs, [], join_parts=False) == runs


# --- curves --------------------------------------------------------------------------------


def test_curves_are_small_pngs_with_joined_segments(tmp_path):
    from PIL import Image

    uploader = FakeUploader()
    uploader.points[("p1", "train/loss")] = [(float(s), 10.0 / (s + 1)) for s in range(0, 700)]
    uploader.points[("p2", "train/loss")] = [(float(s), 9.0 / (s + 1)) for s in range(600, 1000)]
    uploader.points[("r", "train/loss")] = [(float(s), 5.0 / (s + 1)) for s in range(0, 1000)]
    runs = {"base-part1": _url("p1"), "base": _url("p2"), "ramp": _url("r")}
    out = tmp_path / "figures"
    written = wandb_runs.export_curves(
        uploader, runs, ["train/loss", "missing"], out, join_parts=True
    )
    assert written == [out / "wandb-train-loss.png"]
    image = Image.open(written[0])
    assert image.size == (wandb_runs.WIDTH, wandb_runs.HEIGHT)
    assert written[0].stat().st_size < 200_000


def test_spiky_metrics_cut_the_y_axis_at_the_99th_percentile():
    values = [1.0 + 0.01 * (i % 7) for i in range(1000)] + [200.0]
    low, high, clipped = wandb_runs._y_range(values)
    assert clipped and high < 2.0 and low < 1.0
    assert wandb_runs._y_range([1.0, 2.0, 3.0])[2] is False


def test_tick_labels_are_short():
    assert [wandb_runs._fmt(v) for v in (5000, 20000, 80000.0, 2.5, 0.0001)] == [
        "5k",
        "20k",
        "80k",
        "2.5",
        "1.0e-04",
    ]


# --- the trainer's run config --------------------------------------------------------------


def test_run_metadata_records_where_the_run_came_from(monkeypatch):
    from vlm.train import run_metadata

    environ = {
        "VLM_EXPERIMENT": "2026-10-11-demo",
        "VLM_ARM": "ce",
        "VLM_CLUSTER": "tillicum",
        "VLM_GIT_COMMIT": "abc",
        "SLURM_JOB_ID": "42",
    }
    assert run_metadata.run_metadata(environ) == {
        "vlm/experiment": "2026-10-11-demo",
        "vlm/arm": "ce",
        "vlm/cluster": "tillicum",
        "vlm/runner": "tillicum",
        "vlm/git_commit": "abc",
        "vlm/slurm_job_id": "42",
    }
    updates: list[dict[str, Any]] = []
    run = types.SimpleNamespace(
        config=types.SimpleNamespace(update=lambda d, allow_val_change: updates.append(d))
    )
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(run=run))
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    run_metadata.RunMetadataCallback().on_train_begin(None, None, None)
    assert updates and updates[0]["vlm/arm"] == "ce"
    # Ranks without a W&B run (and runs without W&B) are left alone.
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(run=None))
    run_metadata.RunMetadataCallback().on_train_begin(None, None, None)
    assert len(updates) == 1
