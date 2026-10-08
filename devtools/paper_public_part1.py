"""Build the public Part 1 encoding-versus-reading supplement."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CHECKPOINTS = {
    "neo10_2": ("Paranioar/NEO1_0-2B-SFT", 40),
    "neo10_9": ("Paranioar/NEO1_0-9B-SFT", 42),
    "neo15_2": ("Paranioar/NEO1_5-2B-SFT", 40),
    "neo15_9": ("Paranioar/NEO1_5-9B-SFT", 42),
    "sail": ("ByteDance-Seed/SAIL-7B", 32),
    "gemma12": ("google/gemma-4-12B-it", 48),
    "mono": ("OpenGVLab/Mono-InternVL-2B", 24),
    "eve2": ("BAAI/EVE-7B-HD-v2.0", 28),
    "fuyu": ("adept/fuyu-8b", 36),
    "llava15_7": ("llava-hf/llava-1.5-7b-hf", 32),
    "qwen25vl_7": ("Qwen/Qwen2.5-VL-7B-Instruct", 28),
}


def read_mass(path: Path) -> dict:
    """Read bounded summary fields, not archived multi-GB feature vectors."""
    summary = path.with_suffix(".summary.json")
    if summary.is_file():
        return json.loads(summary.read_text())
    decoder = json.JSONDecoder()
    with path.open("rb") as handle:
        head = handle.read(65536).decode()
        handle.seek(max(0, path.stat().st_size - 65536))
        tail = handle.read().decode()
    protocol = decoder.raw_decode(head.split('"protocol":', 1)[1].lstrip())[0]
    curve, end = decoder.raw_decode(tail.rsplit('"layerwise_mass":', 1)[1].lstrip())
    if tail.rsplit('"layerwise_mass":', 1)[1].lstrip()[end:].strip() != "}":
        raise ValueError(f"not a completed mass-only extraction: {path}")
    return {"protocol": protocol, "layerwise_mass": curve, "n_images": None}


def build(
    probes: Path,
    mmvp: Path,
    mass_root: Path | None = None,
    modular_probes: Path | None = None,
    modular_cuts: Path | None = None,
) -> dict:
    with probes.open(newline="") as f:
        probe_rows = list(csv.DictReader(f))
    if modular_probes is not None:
        with modular_probes.open(newline="") as f:
            probe_rows.extend(csv.DictReader(f))
    with mmvp.open(newline="") as f:
        mmvp_rows = {r["tag"]: r for r in csv.DictReader(f)}
    models = []
    for tag, (checkpoint, layers) in CHECKPOINTS.items():
        rows = sorted([r for r in probe_rows if r["tag"] == tag], key=lambda r: int(r["layer"]))
        if rows and (len(rows) != layers or {r["model_id"] for r in rows} != {checkpoint}):
            raise ValueError(f"{tag}: checkpoint/layer mismatch")
        peak = max((float(r["top1"]) for r in rows), default=0.0)
        crossing = next(
            (float(r["normalized_layer"]) for r in rows if float(r["top1"]) >= 0.9 * peak), None
        )
        dependence = None
        if tag in mmvp_rows:
            r = mmvp_rows[tag]
            dependence = {
                "benchmark": "MMVP strict-pair accuracy",
                "intact_pair_accuracy": float(r["intact_pair_accuracy"]),
                "full_cut_pair_accuracy": float(r["full_cut_pair_accuracy"]),
                "knockout_depths": {
                    k: float(r[k]) if r[k] else None for k in ("d20", "d50", "d80")
                },
                "intact_paired_image_signal": float(r["intact_paired_image_signal"]),
                "full_cut_paired_image_signal": float(r["full_cut_paired_image_signal"]),
                "limitation": "matched benchmark text-to-image attention knockout; not shuffled-image answer log-probability",
            }
        elif modular_cuts is not None and (modular_cuts / tag / "metadata.json").is_file():
            metadata = json.loads((modular_cuts / tag / "metadata.json").read_text())
            if metadata["status"] == "complete":
                if metadata["pair_count"] != 150 or metadata["model"]["model_id"] != checkpoint:
                    raise ValueError(f"{tag}: incomplete/mismatched modular cut")
                metrics = metadata["fusion_metrics"]
                dependence = {
                    "benchmark": "MMVP strict-pair accuracy",
                    **{
                        key: metrics[key]
                        for key in (
                            "intact_pair_accuracy",
                            "full_cut_pair_accuracy",
                            "intact_paired_image_signal",
                            "full_cut_paired_image_signal",
                        )
                    },
                    "knockout_depths": {key: metrics[key] for key in ("d20", "d50", "d80")},
                    "protocol": metadata["protocol"],
                    "source": str(modular_cuts / tag / "metadata.json"),
                }
        models.append(
            {
                "tag": tag,
                "checkpoint": checkpoint,
                "layers": layers,
                "encoding_probe_90pct_depth": crossing,
                "encoding_peak_top1": peak if rows else None,
                "encoding_curve": [
                    {"layer": int(r["layer"]), "top1": float(r["top1"])} for r in rows
                ],
                "probe_revisions": sorted({r["revision"] for r in rows}),
                "image_dependence": dependence,
                "verified_probe_rows": len(rows),
                "status": "read from archived CSV; new image-mass measurement pending"
                if rows
                else "pending: no local frozen probe output",
            }
        )
        if mass_root is not None and (mass_root / f"{tag}.json").is_file():
            path = mass_root / f"{tag}.json"
            mass = read_mass(path)
            if mass["protocol"]["model"] != checkpoint or (
                mass["protocol"].get("revision") is not None
                and mass["protocol"]["revision"] not in models[-1]["probe_revisions"]
            ):
                raise ValueError(f"{tag}: image-mass checkpoint differs from probe checkpoint")
            if [r["layer"] for r in mass["layerwise_mass"]] != list(range(1, layers + 1)):
                raise ValueError(f"{tag}: incomplete mass curve")
            models[-1]["image_mass"] = {
                **mass,
                "source": str(path),
                "revision_verified_from_result": mass["protocol"].get("revision") is not None,
            }
            models[-1]["status"] = (
                "encoding probe and image-mass curve available; see image_dependence for knockout availability"
            )
    return {
        "title": "Part 1: visual encoding versus visual reading",
        "models": models,
        "sources": {
            "probes": str(probes),
            "mmvp": str(mmvp),
            "mass_root": str(mass_root) if mass_root else None,
            "modular_probes": str(modular_probes) if modular_probes else None,
            "modular_cuts": str(modular_cuts) if modular_cuts else None,
        },
        "encoding_threshold_definition": "first layer attaining >=90% of that model's maximum recorded top1; not a stability/plateau criterion",
        "separation_notice": "ImageNet attentive-probe encoding and E7 image-mass diagnostics use an image classification set. Reading/dependence uses MMVP knockout. Image mass is diagnostic only and is not evidence that a class fact was encoded.",
        "status": "Archived probes/knockouts joined to newly measured mass curves when provided; missing measurements remain explicit.",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--probes", type=Path, default=Path("artifacts/native_attentive_probe_strict9.csv")
    )
    p.add_argument(
        "--mmvp", type=Path, default=Path("artifacts/mmvp_native_fusion_window_metrics.csv")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mass-root", type=Path)
    p.add_argument(
        "--modular-probes",
        type=Path,
        default=Path("artifacts/encoder_backed_llm_attentive_probe.csv"),
    )
    p.add_argument("--modular-cuts", type=Path)
    a = p.parse_args()
    result = build(a.probes, a.mmvp, a.mass_root, a.modular_probes, a.modular_cuts)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
