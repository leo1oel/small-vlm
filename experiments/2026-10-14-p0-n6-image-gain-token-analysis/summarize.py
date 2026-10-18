"""`token_image_gain.py summarize` with a shard loader that reads each array once.

The approved loader (commit de8ba99) reads a shard's `ids` from the npz again for every
sample and keeps a view of it, so each of the 50,000 samples pins a whole shard's ids
(8-15 MB) and job 365044 was OOM-killed at 16 GB within seconds. This loader reads every
field once per shard and copies the per-sample slices; the alignment, the gain threshold,
the bootstrap and the output are token_image_gain's own, unchanged:

    python experiments/2026-10-14-p0-n6-image-gain-token-analysis/summarize.py summarize ...
"""

import glob

import numpy as np
import token_image_gain


def load_shards(pattern: str) -> dict[str, dict[str, np.ndarray]]:
    """key -> {ids, nll_right[, nll_shuffled]} over every shard matching `pattern`."""
    out: dict[str, dict[str, np.ndarray]] = {}
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no shards match {pattern}")
    for path in paths:
        with np.load(path) as data:
            offsets, keys = data["offsets"], data["keys"]
            fields = ("ids", "nll_right", "nll_shuffled")
            values = {f: data[f] for f in fields if f in data.files}
        for row, key in enumerate(keys):
            span = slice(offsets[row], offsets[row + 1])
            out[str(key)] = {f: v[span].copy() for f, v in values.items()}
    return out


token_image_gain.load_shards = load_shards

if __name__ == "__main__":
    token_image_gain.main()
