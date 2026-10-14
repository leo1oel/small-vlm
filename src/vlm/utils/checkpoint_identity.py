"""Identify the checkpoints a distillation recipe was validated with, wherever they live.

The visual-effect, visual-credit and reverse-native recipes only hold with the exact
Stage-1 students and encoder-backed teachers their audits used. load_model checks them
by the sha256 of the checkpoint's model.safetensors, so a copy fetched from Azure on
another cluster passes, while another run or another step of the same run fails.

Checkpoints trained on Tillicum also record absolute paths to other checkpoints in
their config.json (an external Stage-1 encoder's ``armc_checkpoint``).
`relocate_recorded_checkpoint` maps such a path under this cluster's VLM_CHECKPOINTS,
which keeps the Tillicum layout (docs/clusters/data.md).
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)

# Tillicum's VLM_CHECKPOINTS, the root under which its checkpoints record paths.
TILLICUM_CHECKPOINTS = PurePosixPath("/gpfs/scrubbed/jiawei/vision-distill-stage1")
WEIGHTS = "model.safetensors"


@dataclass(frozen=True)
class ApprovedCheckpoint:
    """A checkpoint named by its path under VLM_CHECKPOINTS and its weights' sha256."""

    name: str
    weights_sha256: str


ARM_C_COPY_LAYERWISE = ApprovedCheckpoint(
    "campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-layerwise-w02-fixed/checkpoint-12520",
    "7ff28f73f661b67b5acd8a8b850e9be858c6f52b6f6b9290914b2fd8b1439a7f",
)
ARM_E_ATTN_COPY = ApprovedCheckpoint(
    "campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520",
    "ba1b52de6da1da86579bd18886d5c2f44a435e4ade37c0f83bde449326446fc0",
)
SIGLIP2_CAPTION_TEACHER = ApprovedCheckpoint(
    "caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667",
    "4d01592b10774c6798f5e9bc4952d072a0ce3f1c4e88387b37a07e463e423814",
)
ARM_C_ENCODER_CAPTION_TEACHER = ApprovedCheckpoint(
    "caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667",
    "a69e945a426d5e1d2cded9fa5f283d21a3f1a1fb1e7a7d5be132200dd64d9f5e",
)


@functools.cache
def _file_sha256(path: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns  # cache key only: a rewritten file is hashed again
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def weights_sha256(checkpoint: str | os.PathLike[str]) -> str | None:
    """The sha256 of the checkpoint's model.safetensors, or None when it has none."""
    path = Path(checkpoint) / WEIGHTS
    if not path.is_file():
        return None
    stat = path.stat()
    return _file_sha256(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def checkpoint_identity_error(
    checkpoint: str | None, approved: Sequence[ApprovedCheckpoint], role: str
) -> str | None:
    """Why `checkpoint` is not one of `approved`, or None when its weights match one."""
    names = " or ".join(
        f"{item.name} ({WEIGHTS} sha256 {item.weights_sha256})" for item in approved
    )
    if not checkpoint:
        return f"{role} is required: {names}"
    digest = weights_sha256(checkpoint)
    if digest is None:
        return f"{role} {checkpoint} has no {WEIGHTS}; expected {names}"
    if any(digest == item.weights_sha256 for item in approved):
        return None
    return f"{role} {checkpoint} has {WEIGHTS} sha256 {digest}; expected {names}"


def relocate_recorded_checkpoint(recorded: str) -> str:
    """Map a checkpoint path recorded on Tillicum under this cluster's VLM_CHECKPOINTS.

    The profile's copy wins whenever it exists, so a run never reads a checkpoint from
    outside its own roots; on Tillicum both name the same directory. A path outside
    Tillicum's checkpoint root, or one with no copy under VLM_CHECKPOINTS, is returned
    unchanged.
    """
    root = os.environ.get("VLM_CHECKPOINTS")
    path = PurePosixPath(recorded)
    if not root or not path.is_relative_to(TILLICUM_CHECKPOINTS):
        return recorded
    local = Path(root) / path.relative_to(TILLICUM_CHECKPOINTS)
    if not local.exists():
        return recorded
    if str(local) != recorded:
        log.info("Reading recorded checkpoint %s from %s", recorded, local)
    return str(local)
