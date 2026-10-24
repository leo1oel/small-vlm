"""Perceptual image hashes that keep Stage-2 and evaluation images out of Stage-1 data.

The same image reaches different datasets re-encoded, resized or converted, so byte
hashes miss most copies. ``dhash_pair`` returns two 64-bit difference hashes of the
image's area-averaged luminance, one over horizontal neighbours (a 9x8 grid) and one over
vertical neighbours (8x9): JPEG re-encoding and resizing change few bits of either.

A Stage-1 source drops an image when one entry of the exclusion set, which
``devtools/build_stage1_exclusion_hashes.py`` writes once from the Stage-2 training
images and the evaluation sets, is within ``radius`` bits of it in both hashes. The
radius is needed because re-encoding noise flips a bit wherever two neighbouring cells of
a flat region are nearly equal; requiring both directions keeps images that only share a
layout (white product shots, web pages, document pages), which match in one hash far
more often than in both.
"""

from __future__ import annotations

import hashlib
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

# Bumped whenever dhash_pair changes, so an exclusion file built by another version is refused.
DHASH_VERSION = "dhash-hv-2x64-rgb-l-box-v2"


def _bits(compared: np.ndarray) -> int:
    return int(np.packbits(compared.reshape(-1)).view(">u8")[0])


def dhash_pair(image: Image.Image) -> tuple[int, int]:
    """(horizontal, vertical) difference hashes: a bit is set when a luminance cell is
    brighter than its right (horizontal) or lower (vertical) neighbour, read row-major."""
    gray = image.convert("RGB").convert("L")
    wide = np.asarray(gray.resize((9, 8), Image.Resampling.BOX), dtype=np.int16)
    tall = np.asarray(gray.resize((8, 9), Image.Resampling.BOX), dtype=np.int16)
    return _bits(wide[:, 1:] < wide[:, :-1]), _bits(tall[1:, :] < tall[:-1, :])


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@cache
def flip_masks(radius: int) -> np.ndarray:
    """Every 64-bit mask with at most ``radius`` bits set, zero first."""
    if not 0 <= radius <= 3:
        raise ValueError(f"Hamming radius must be 0-3, got {radius}")
    masks = [0]
    for bits in range(1, radius + 1):
        masks += [sum(1 << bit for bit in chosen) for chosen in combinations(range(64), bits)]
    return np.asarray(masks, dtype=np.uint64)


def sorted_unique_pairs(horizontal: np.ndarray, vertical: np.ndarray) -> np.ndarray:
    """The (2, N) uint64 layout of an exclusion file: unique pairs sorted by both hashes."""
    pairs = np.unique(np.stack([horizontal, vertical], axis=1).astype(np.uint64), axis=0)
    return np.ascontiguousarray(pairs.T)


class ExclusionHashes:
    """A (2, N) uint64 array of (horizontal, vertical) hashes sorted by the horizontal one,
    memory-mapped so forked loader workers share it."""

    def __init__(self, path: str | Path, expected_sha256: str | None = None) -> None:
        self.path = Path(path).expanduser().resolve()
        self.sha256 = file_sha256(self.path)
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError(
                f"exclusion hashes {self.path} have sha256 {self.sha256}, "
                f"expected {expected_sha256}"
            )
        hashes = np.load(self.path, mmap_mode="r")
        if hashes.dtype != np.uint64 or hashes.ndim != 2 or hashes.shape[0] != 2:
            raise ValueError(f"exclusion hashes must be a (2, N) uint64 array, got {hashes.shape}")
        self.horizontal, self.vertical = hashes[0], hashes[1]
        if self.horizontal.size > 1 and not bool(
            np.all(self.horizontal[1:] >= self.horizontal[:-1])
        ):
            raise ValueError("exclusion hashes must be sorted by the horizontal hash")

    def __len__(self) -> int:
        return int(self.horizontal.size)

    def __contains__(self, pair: tuple[int, int]) -> bool:
        return self.near(pair, 0)

    def near(self, pair: tuple[int, int], radius: int) -> bool:
        """Whether one stored pair is within ``radius`` bits of ``pair`` in both hashes."""
        if not self.horizontal.size:
            return False
        keys = np.uint64(pair[0]) ^ flip_masks(radius)
        low = np.searchsorted(self.horizontal, keys, side="left")
        high = np.searchsorted(self.horizontal, keys, side="right")
        vertical = np.uint64(pair[1])
        for start, stop in zip(low[high > low], high[high > low], strict=True):
            distance = np.bitwise_count(self.vertical[start:stop] ^ vertical)
            if bool(np.any(distance <= radius)):
                return True
        return False
