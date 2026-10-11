"""The W&B side of an experiment record (docs/experiment-workflow.md#weights-and-biases).

Every training run logs to project `small-vlm` under entity
`leonardo666-tsinghua-university`, grouped by the experiment id and named `<id>/<arm>`
(devtools/wandb_env.sh sets this up in the launchers). This module serves
`devtools/experiments.py wandb`:

- `find_offline_runs` and `read_offline_run` find the offline runs under a spec's
  `output_root` and read each one's recorded name and Slurm job id;
- `label_runs` names each run after the spec's arm (matched through its Slurm job id,
  else its directory, else its recorded name);
- `Uploader` uploads an offline run with `wandb sync` and then names, groups and tags it
  like a live run, and lists a group's runs for the spec's `wandb.runs`;
- `export_curves` draws 1-3 key metrics across the arms as small PNGs for the spec's
  `figures/` and the Linear results comment.

`wandb` and Pillow are imported only when used, so importing this module is cheap.
The W&B key comes from `WANDB_API_KEY` (devtools/bws_secrets.py fills it from Bitwarden).
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

ENTITY = "leonardo666-tsinghua-university"
PROJECT = "small-vlm"
OFFLINE_PREFIX = "offline-run-"
# Directory names that say nothing about the arm: W&B's own and the launchers' wrappers.
NEUTRAL_DIRS = {"wandb", "out", "runs"}
# Records read from the head of a .wandb file before giving up on the run and its
# environment record (both are written within the first few records).
HEAD_RECORDS = 200
# A run whose data file changed this recently may still be training; uploading it then
# would leave a truncated copy that later uploads skip as already present.
ACTIVE_WINDOW_S = 600

Runner = Callable[..., subprocess.CompletedProcess[str]]


def entity() -> str:
    return os.environ.get("WANDB_ENTITY") or ENTITY


def project() -> str:
    return os.environ.get("WANDB_PROJECT") or PROJECT


def run_url(run_id: str, entity_: str | None = None, project_: str | None = None) -> str:
    return f"https://wandb.ai/{entity_ or entity()}/{project_ or project()}/runs/{run_id}"


def group_url(group: str, entity_: str | None = None, project_: str | None = None) -> str:
    return (
        f"https://wandb.ai/{entity_ or entity()}/{project_ or project()}"
        f"/groups/{quote(group, safe='')}/workspace"
    )


def run_id_from_url(url: str) -> str:
    return url.rstrip("/").rsplit("/runs/", 1)[-1].split("/")[0].split("?")[0]


@dataclass
class OfflineRun:
    path: Path  # the offline-run-<stamp>-<id> directory
    run_id: str
    name: str = ""  # the display name the run was started with
    job_id: str = ""  # SLURM_JOB_ID recorded in its environment
    label: str = ""  # the arm label, set by label_runs

    @property
    def synced(self) -> bool:
        """`wandb sync` leaves run-<id>.wandb.synced next to the data once uploaded."""
        return (self.path / f"run-{self.run_id}.wandb.synced").exists()

    def active(self, now: float | None = None) -> bool:
        """True while the job may still be writing it (its data changed in ACTIVE_WINDOW_S)."""
        data = self.path / f"run-{self.run_id}.wandb"
        now = time.time() if now is None else now
        return data.exists() and now - data.stat().st_mtime < ACTIVE_WINDOW_S


def find_offline_runs(root: Path) -> list[Path]:
    """Offline run directories under `root`, oldest first; checkpoints are not searched."""
    found = []
    for dirpath, dirnames, _ in os.walk(root):
        keep = []
        for name in dirnames:
            if name.startswith(OFFLINE_PREFIX):
                found.append(Path(dirpath) / name)
            elif not name.startswith("checkpoint-") and name not in ("hydra", "code"):
                keep.append(name)
        dirnames[:] = keep
    # offline-run-YYYYMMDD_HHMMSS-<id>: the name sorts by start time.
    return sorted(found, key=lambda p: (p.name, str(p)))


def read_offline_run(path: Path) -> OfflineRun:
    """The run id, name and Slurm job id recorded at the head of an offline run."""
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore

    data_file = next(path.glob("run-*.wandb"))
    run = OfflineRun(path=path, run_id=data_file.stem.removeprefix("run-"))
    store = datastore.DataStore()
    store.open_for_scan(str(data_file))
    for _ in range(HEAD_RECORDS):
        data = store.scan_data()
        if data is None:
            break
        record = pb.Record()
        record.ParseFromString(data)
        kind = record.WhichOneof("record_type")
        if kind == "run" and not run.name:
            run.name = record.run.display_name
        elif kind == "environment":
            run.job_id = dict(record.environment.slurm).get("job_id", "")
        if run.name and run.job_id:
            break
    return run


def _path_label(run: OfflineRun, root: Path) -> str:
    try:
        parts = run.path.relative_to(root).parts[:-1]
    except ValueError:
        parts = ()
    return "-".join(p for p in parts if p not in NEUTRAL_DIRS)


def label_runs(
    runs: Iterable[OfflineRun], root: Path, jobs: Iterable[Mapping[str, Any]]
) -> list[OfflineRun]:
    """Give each run its arm label, unique within the experiment.

    A run whose Slurm job is in the spec's `jobs:` takes that job's arm (with `/<kind>`
    unless the kind is `train`); otherwise the directories between `root` and its `wandb`
    directory name it, and failing that, the name it was started with. Runs sharing a
    label (a crashed segment and its resubmission, a repeated smoke) keep it for the
    first run the spec lists, else the oldest, and the others get `-part<n>` by start time.
    """
    by_job = {str(job.get("id")): job for job in jobs if isinstance(job, Mapping)}
    groups: dict[str, list[tuple[OfflineRun, bool]]] = {}
    ordered = list(runs)
    for run in ordered:
        job = by_job.get(run.job_id)
        listed = job is not None and bool(job.get("arm"))
        if listed:
            kind = str(job.get("kind") or "train")
            base = str(job["arm"]) + ("" if kind == "train" else f"/{kind}")
        else:
            base = _path_label(run, root) or run.name or run.run_id
        groups.setdefault(base, []).append((run, listed))
    for base, members in groups.items():
        plain = next((run for run, listed in members if listed), members[0][0])
        for index, (run, _) in enumerate(members, start=1):
            run.label = base if run is plain else f"{base}-part{index}"
    return ordered


@dataclass
class Uploader:
    """Uploads offline runs and names them; `api` is a `wandb.Api` (or a test double)."""

    api: Any
    entity: str = field(default_factory=entity)
    project: str = field(default_factory=project)
    run: Runner = subprocess.run

    @classmethod
    def from_env(cls) -> Uploader:
        import wandb

        return cls(api=wandb.Api(timeout=60))

    def exists(self, run_id: str) -> bool:
        try:
            self.api.run(f"{self.entity}/{self.project}/{run_id}")
        except Exception:  # wandb raises CommError / ValueError for a missing run
            return False
        return True

    def sync(self, run: OfflineRun) -> None:
        """`wandb sync` one offline run into the project; raises on failure."""
        result = self.run(
            [
                sys.executable,
                "-m",
                "wandb",
                "sync",
                "--entity",
                self.entity,
                "--project",
                self.project,
                "--no-sync-tensorboard",
                str(run.path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
            raise RuntimeError(f"wandb sync {run.path} failed: {' | '.join(tail)}")

    def annotate(
        self, run_id: str, name: str, group: str, tags: Iterable[str], config: Mapping[str, Any]
    ) -> bool:
        """Name, group and tag a run and add the `vlm/` provenance config; False if already so."""
        api_run = self.api.run(f"{self.entity}/{self.project}/{run_id}")
        tags = set(api_run.tags or []) | set(tags)
        config = {k: v for k, v in config.items() if v}
        if (
            api_run.name == name
            and api_run.group == group
            and tags == set(api_run.tags or [])
            and all(api_run.config.get(k) == v for k, v in config.items())
        ):
            return False
        api_run.name = name
        api_run.group = group
        api_run.tags = sorted(tags)
        api_run.config.update(config)
        api_run.update()
        return True

    def group_runs(self, group: str) -> dict[str, str]:
        """{run name: run URL} for every run in the group, oldest first."""
        runs = self.api.runs(
            f"{self.entity}/{self.project}", filters={"group": group}, order="+created_at"
        )
        return {r.name: run_url(r.id, self.entity, self.project) for r in runs}

    def history(self, run_id: str, metric: str, samples: int = 2000) -> list[tuple[float, float]]:
        """(step, value) pairs of a metric, sampled by W&B to at most `samples` rows."""
        api_run = self.api.run(f"{self.entity}/{self.project}/{run_id}")
        rows = api_run.history(keys=[metric, "train/global_step"], samples=samples, pandas=False)
        if not rows:  # a metric logged without the trainer's step (e.g. by an eval script)
            rows = api_run.history(keys=[metric], samples=samples, pandas=False)
        points = []
        for row in rows:
            value = row.get(metric)
            step = row.get("train/global_step", row.get("_step"))
            if isinstance(value, int | float) and isinstance(step, int | float):
                if math.isfinite(value):
                    points.append((float(step), float(value)))
        return sorted(points)


# --- curves -------------------------------------------------------------------------------

# The validated light-mode categorical order (dataviz reference palette), in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
WIDTH, HEIGHT = 960, 540
MAX_SERIES = len(SERIES)


def figure_name(metric: str) -> str:
    return "wandb-" + re.sub(r"[^a-z0-9]+", "-", metric.lower()).strip("-") + ".png"


def _bucket(points: list[tuple[float, float]], buckets: int = 400) -> list[tuple[float, float]]:
    """Mean of each step bucket: a light smoothing that keeps the PNG small and readable."""
    if len(points) <= buckets:
        return points
    lo, hi = points[0][0], points[-1][0]
    width = (hi - lo) / buckets or 1.0
    sums: dict[int, list[float]] = {}
    for x, y in points:
        b = min(int((x - lo) / width), buckets - 1)
        acc = sums.setdefault(b, [0.0, 0.0, 0.0])
        acc[0] += x
        acc[1] += y
        acc[2] += 1
    return [(acc[0] / acc[2], acc[1] / acc[2]) for _, acc in sorted(sums.items())]


def _ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    start = math.ceil(lo / step) * step
    return [start + i * step for i in range(int((hi - start) / step) + 1)]


def _fmt(value: float) -> str:
    if abs(value) >= 1000:
        for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
            if abs(value) >= scale:
                return f"{value / scale:.4g}{suffix}"
    if value != 0 and abs(value) < 1e-3:
        return f"{value:.1e}"
    return f"{value:.4g}"


def _y_range(values: list[float]) -> tuple[float, float, bool]:
    """(low, high, clipped): the top is the 99th percentile when a few spikes (a step-0
    shock, a grad-norm burst) would otherwise flatten everything else."""
    ordered = sorted(values)
    low, high = ordered[0], ordered[-1]
    p99 = ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))]
    clipped = high - low > 0 and (high - p99) > 2 * (p99 - low)
    if clipped:
        high = p99
    pad = (high - low) * 0.05 or abs(high) * 0.05 or 1.0
    return low - pad, high + pad, clipped


def render_chart(series: Mapping[str, list[tuple[float, float]]], title: str, path: Path) -> None:
    """Draw one metric across arms as a PNG line chart: one y-axis and a legend in series order."""
    from PIL import Image, ImageDraw, ImageFont

    series = {k: _bucket(v) for k, v in list(series.items())[:MAX_SERIES] if v}
    if not series:
        raise ValueError(f"no data to plot for {title}")
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    image = Image.new("RGB", (WIDTH, HEIGHT), SURFACE)
    draw = ImageDraw.Draw(image)
    xs = [x for pts in series.values() for x, _ in pts]
    ys = [y for pts in series.values() for _, y in pts]
    x_lo, x_hi = min(xs), max(xs)
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0
    y_lo, y_hi, clipped = _y_range(ys)
    left, right, top = 80, WIDTH - 240, 48
    bottom = HEIGHT - 56

    def px(x: float) -> float:
        return left + (x - x_lo) / (x_hi - x_lo) * (right - left)

    def py(y: float) -> float:
        return bottom - (y - y_lo) / (y_hi - y_lo) * (bottom - top)

    note = "  (y-axis cut at the 99th percentile)" if clipped else ""
    draw.text((left, 14), title, fill=INK, font=font)
    if note:
        draw.text((left + draw.textlength(title, font=font), 16), note, fill=MUTED, font=small)
    for tick in _ticks(y_lo, y_hi):
        y = py(tick)
        draw.line([(left, y), (right, y)], fill=GRID, width=1)
        draw.text((left - 8, y), _fmt(tick), fill=MUTED, font=small, anchor="rm")
    for tick in _ticks(x_lo, x_hi):
        x = px(tick)
        draw.line([(x, bottom), (x, bottom + 4)], fill=MUTED, width=1)
        draw.text((x, bottom + 8), _fmt(tick), fill=MUTED, font=small, anchor="mt")
    draw.line([(left, bottom), (right, bottom)], fill=MUTED, width=1)
    draw.text(
        ((left + right) / 2, HEIGHT - 22), "optimizer step", fill=MUTED, font=small, anchor="mm"
    )
    # Lines are drawn on a layer and pasted through the plot box, which clips the spikes.
    layer = image.copy()
    pen = ImageDraw.Draw(layer)
    for index, pts in enumerate(series.values()):
        color = SERIES[index]
        coords = [(px(x), py(y)) for x, y in pts]
        if len(coords) > 1:
            pen.line(coords, fill=color, width=2, joint="curve")
        else:
            x, y = coords[0]
            pen.ellipse([(x - 4, y - 4), (x + 4, y + 4)], fill=color)
    box = (left, top, right + 1, bottom + 1)
    image.paste(layer.crop(box), box[:2])
    for index, label in enumerate(series):
        color = SERIES[index]
        # Legend at the right, in series order; the colored swatch carries identity.
        ly = top + index * 24
        draw.line([(right + 16, ly + 8), (right + 36, ly + 8)], fill=color, width=3)
        draw.text((right + 42, ly), label[:28], fill=INK, font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=True)


def export_curves(
    uploader: Uploader,
    runs: Mapping[str, str],
    metrics: Iterable[str],
    out_dir: Path,
    join_parts: bool = False,
) -> list[Path]:
    """One PNG per metric with a line per arm; `runs` maps arm label to run URL.

    With `join_parts`, `<arm>-part<n>` runs (a crashed segment and its resubmission) are
    drawn as one line with `<arm>`, the later segment winning where their steps overlap.
    """
    written = []
    for metric in metrics:
        series: dict[str, dict[float, float]] = {}
        for label, url in runs.items():
            key = re.sub(r"-part\d+$", "", label) if join_parts else label
            points = uploader.history(run_id_from_url(url), metric)
            if points:
                series.setdefault(key, {}).update(points)
        if not series:
            print(f"warning: no run logged {metric}; skipped", file=sys.stderr)
            continue
        if len(series) > MAX_SERIES:
            print(
                f"warning: {metric}: drawing the first {MAX_SERIES} of {len(series)} arms; "
                "pick them with --arm",
                file=sys.stderr,
            )
        target = out_dir / figure_name(metric)
        render_chart({k: sorted(v.items()) for k, v in series.items()}, metric, target)
        written.append(target)
    return written
