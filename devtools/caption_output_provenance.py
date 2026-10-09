"""Bind resumable caption outputs to the checkpoint and settings that wrote them.

The caption generators resume by skipping images already present in the output
JSON. Without provenance, rerunning into the same output with a different
checkpoint silently mixes two models' captions in one file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def checkpoint_fingerprint(checkpoint: Path) -> dict[str, Any]:
    checkpoint = checkpoint.resolve()
    files = sorted(
        [*checkpoint.glob("*.safetensors"), *checkpoint.glob("*.json")], key=lambda p: p.name
    )
    if not files:
        raise FileNotFoundError(f"checkpoint has no weights or config files: {checkpoint}")
    return {
        "checkpoint": str(checkpoint),
        "files": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in files},
    }


def bind_caption_output(output: Path, checkpoint: Path, settings: dict[str, Any]) -> None:
    """Record or verify the provenance sidecar before any caption is reused."""
    path = output.with_suffix(".provenance.json")
    expected = {**checkpoint_fingerprint(checkpoint), "settings": settings}
    if path.exists():
        recorded = json.loads(path.read_text())
        if recorded != expected:
            raise ValueError(
                f"{output} was written by a different checkpoint or settings; "
                f"use a new output path (recorded {path})"
            )
        return
    if output.exists():
        raise ValueError(
            f"{output} exists without provenance, so its captions cannot be attributed to "
            f"{checkpoint}; use a new output path"
        )
    path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
