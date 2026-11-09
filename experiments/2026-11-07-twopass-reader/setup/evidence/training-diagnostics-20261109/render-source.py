"""Prepare SMA-65 report figures from the accepted public full-precision records."""

import argparse
import datetime
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
D = args.workspace.resolve()
E = D / "pr-101/experiments/2026-11-07-twopass-reader"
OUT = args.output.resolve() if args.output else D / "training-figures-a02"
HEAD = "16c9545e2cf2d8aaddb06c108df1efe47bf97608"
ARMS = [("n-twopass", "P", "#0072B2"), ("n-twopass-sep", "P+R", "#D55E00")]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(arm, label, color):
    evidence = E / "setup/evidence" / f"formal-complete-{arm}-a01"
    audit_raw = (evidence / "audit.json").read_bytes()
    audit = json.loads(audit_raw)
    prepared = json.loads((D / "formal-completion-reports" / arm / "preparation.json").read_text())
    assert sha(audit_raw) == prepared["audit_sha256"]
    assert audit["status"] == "passed" and audit["head"] == HEAD
    assert audit["full_public_metrics_contiguous"] and audit["all_exported_metrics_finite"]
    identity = json.loads((evidence / "metrics-archive.json").read_text())
    compressed = (D / "formal-completion-reports" / arm / "training-metrics.jsonl.gz").read_bytes()
    assert len(compressed) == identity["gzip_bytes"] and sha(compressed) == identity["gzip_sha256"]
    raw = gzip.decompress(compressed)
    assert len(raw) == identity["original_bytes"] and sha(raw) == identity["original_sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == identity["rows"] == audit["total_steps"] == 22667
    assert [r["step"] for r in rows] == list(range(1, 22668))
    arrays = {key: np.array([r[key] for r in rows], dtype=float) for key in
              ("loss", "caption_two_pass_ce", "grad_norm", "train_runtime", "peak_memory_allocated_gib")}
    assert all(np.isfinite(values).all() for values in arrays.values())
    assert (np.diff(arrays["train_runtime"]) >= 0).all()
    assert arrays["loss"][-1] == audit["final_loss"]
    assert arrays["peak_memory_allocated_gib"].max() == audit["peak_memory_gib"]
    guard = audit["post_warmup_guard"]
    assert guard["status"] == "passed" and guard["window"] == [681, 880]
    assert guard["median_window"] == [700, 880]
    assert float(np.median(arrays["grad_norm"][699:880])) == guard["median"]
    assert float(arrays["grad_norm"][680:880].max()) == guard["grad_norm"]
    assert 681 + int(arrays["grad_norm"][680:880].argmax()) == guard["offending_step"]
    assert guard["threshold"] == 10 * guard["median"]
    summary = dict(arm=arm, label=label, job_id=audit["job_id"], rows=len(rows),
                   audit_sha256=sha(audit_raw), original_metrics_sha256=sha(raw),
                   gzip_sha256=sha(compressed), source_metadata=str((evidence / "metrics-archive.json").relative_to(E)),
                   final_reported_training_loss=float(arrays["loss"][-1]),
                   final_reported_two_pass_ce=float(arrays["caption_two_pass_ce"][-1]),
                   peak_memory_gib=float(arrays["peak_memory_allocated_gib"].max()),
                   last_reported_train_runtime_seconds=float(arrays["train_runtime"][-1]),
                   post_warmup_guard=guard)
    return dict(label=label, color=color, arrays=arrays, summary=summary)


data = [load(*arm) for arm in ARMS]
OUT.mkdir(exist_ok=False)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .2, "figure.facecolor": "white"})
steps = np.arange(1, 22668)


def finish(fig, name, footer):
    fig.text(.5, .015, footer, ha="center", va="bottom", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .065, 1, .94))
    fig.savefig(OUT / name, dpi=160, facecolor="white")
    plt.close(fig)
    assert (OUT / name).stat().st_size < 1_000_000


fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
fig.suptitle("SMA-65: reported training loss, seed 42")
for row in data:
    values = row["arrays"]["loss"]
    # Explicit trailing mean: no interpolation, resampling, or checkpoint selection.
    mean = np.convolve(values, np.ones(100) / 100, mode="valid")
    for ax in axes:
        ax.plot(steps, values, color=row["color"], alpha=.18, lw=.4)
        ax.plot(steps[99:], mean, color=row["color"], lw=1.6, label=row["label"])
    axes[0].scatter([1], [values[0]], color=row["color"], s=15, zorder=3)
axes[0].set(xscale="log", xlim=(1, 22667), xlabel="Optimizer step (log scale)", ylabel="Reported training loss",
            title="Complete trajectory")
axes[1].set(xlim=(681, 22667), xlabel="Optimizer step", ylabel="Reported training loss", title="After warmup")
tail = np.concatenate([row["arrays"]["loss"][680:] for row in data])
axes[1].set_ylim(max(0, float(tail.min()) - .05), float(tail.max()) + .05)
for ax in axes:
    ax.legend(frameon=False)
finish(fig, "training-loss.png", "Faint: every optimizer step. Solid: trailing 100-step mean. Training diagnostics; held-out results are separate.")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
fig.suptitle("SMA-65: prescribed post-warmup gradient check")
axes[0].axvspan(1, 680, color="#bdbdbd", alpha=.15, label="Warmup; guard exempt")
for row, style in zip(data, ["--", ":"], strict=True):
    values = row["arrays"]["grad_norm"]
    guard = row["summary"]["post_warmup_guard"]
    axes[0].plot(steps[:880], values[:880], color=row["color"], lw=.9, label=row["label"])
    axes[1].plot(steps[680:880], values[680:880], color=row["color"], lw=1, label=row["label"])
    axes[1].axhline(guard["threshold"], color=row["color"], ls=style, lw=1.2,
                    label=f"{row['label']} threshold {guard['threshold']:.3f}")
    axes[1].scatter([guard["offending_step"]], [guard["grad_norm"]], color=row["color"], s=28, zorder=4)
axes[0].set(xlim=(1, 880), yscale="log", xlabel="Optimizer step", ylabel="Reported gradient norm",
            title="Warmup and guard interval")
axes[1].set(xlim=(681, 880), ylim=(0, 27), xlabel="Optimizer step", ylabel="Reported gradient norm",
            title="Guard interval: steps 681–880")
for ax in axes:
    ax.legend(frameon=False, fontsize=8)
finish(fig, "post-warmup-gradient-check.png", "Original rule: max over steps 681–880 versus 10× median over steps 700–880. Both accepted checks passed; clipping is 1.0.")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
fig.suptitle("SMA-65: recorded training resources")
for row in data:
    arrays = row["arrays"]
    axes[0].plot(steps, arrays["train_runtime"] / 3600, color=row["color"], lw=1.5, label=row["label"])
    axes[1].plot(steps, np.maximum.accumulate(arrays["peak_memory_allocated_gib"]),
                 color=row["color"], lw=1.5, label=row["label"])
axes[0].set(xlim=(1, 22667), xlabel="Optimizer step", ylabel="Reported cumulative training runtime (h)")
axes[1].set(xlim=(1, 22667), xlabel="Optimizer step", ylabel="Peak CUDA allocation (GiB)",
            title="Maximum reported through each step")
for ax in axes:
    ax.legend(frameon=False)
finish(fig, "training-resources.png", "Memory: cumulative maximum of reported step peaks. Runtime excludes separate staging/evaluation jobs; it is not total allocation time.")

requirements = sorted(f"{p.metadata['Name']}=={p.version}" for p in importlib.metadata.distributions())
(OUT / "plot-requirements.txt").write_text("\n".join(requirements) + "\n")
readme = """# SMA-65 training diagnostics

Prepared from the two accepted, complete public full-precision training curves.
Each compressed archive and its decompressed bytes were matched to the previously
accepted SHA256 identities, and all 22,667 optimizer steps were checked in order.
The original step-880 gradient-guard values are recomputed exactly before plotting.

`training-loss.png` shows every reported Trainer loss and a labelled trailing
100-step mean. It does not substitute pooled `caption_two_pass_ce` for Trainer loss.
`post-warmup-gradient-check.png` shows the original, already-passed check.
`training-resources.png` plots reported cumulative training runtime and the cumulative
maximum of reported per-step CUDA allocation peaks. Runtime is not the complete
platform allocation or staging time.

These are training diagnostics, not held-out comparisons or scientific acceptance.
They are prepared for the final results report; no new job, seed or arm was run.
Raw curves remain on NAS and in the final trainer states; the local gzip copies
remain unchanged. The rendering environment is separate from the frozen training runtime.
"""
(OUT / "README.md").write_text(readme)
(OUT / "render-source.py").write_bytes(Path(__file__).read_bytes())
receipt = dict(status="prepared-for-final-report", at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               scientific_commit=HEAD, arms=[r["summary"] for r in data],
               script_sha256=sha(Path(__file__).read_bytes()), python=platform.python_version(),
               matplotlib=matplotlib.__version__, numpy=np.__version__,
               training_changed=False, original_metrics_preserved=True, scientific_acceptance=False,
               public_report_posted=False, files=[dict(name=p.name, bytes=p.stat().st_size, sha256=sha(p.read_bytes()))
                                                for p in sorted(OUT.iterdir())])
(OUT / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(dict(status=receipt["status"], directory=str(OUT), figures=3,
                      accepted_training_steps_per_arm=22667, source_sha_verified=True)))
