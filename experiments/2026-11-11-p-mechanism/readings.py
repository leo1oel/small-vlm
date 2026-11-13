"""Where text reads the image rows, next to where those rows become word level.

  uv run --no-sync python experiments/2026-11-11-p-mechanism/readings.py [results dir]

Reads results/dla/summary.json (devtools/caption_image_message_dla.py summarize over
N-dist, X-dist, S-own's and P's C1 splits) and results/words/word-level.json
(devtools/image_word_level.py analyze), writes results/readings.json.

Per DLA run, from the per-layer image-specific DLA of the image message on COCO-1000
content tokens (correct minus shuffled image, nats per token, ``dla_img_specific``):
  centre     the DLA-weighted mean layer, sum l * max(d_l, 0) / sum max(d_l, 0)
  early      the share of the summed positive image-specific DLA written in layers 1-14
  half       the first layer by which half of the summed positive DLA has been written

Per model, the word-level layers of the rows that text reads (its single pass, or the
second pass of a two-pass model; P's and S-own's encoder pass, pass 1, is listed too):
for each target and readout of word-level.json: the first layer whose top-1 excess over
shuffled names has a 95% interval above 0, the first whose interval clears the random
network's peak excess (the bar this experiment uses for "word level"), and the first layers
whose excess reaches 90% of the stream's own peak and of the tower's layer-0 excess.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EARLY = 14
RANDOM = "n-dist-random"  # the random-network word-level stream, the bar for "word level"
# DLA run name -> word-level stream of the rows that run's text reads.
READ_STREAMS = {
    "n-dist": "n-dist",
    "x-dist": "x-dist",
    "s-own:full": "s-own/pass2",
    "p:full": "p/pass2",
}


def reading_profile(layers: dict[str, dict[str, float]]) -> dict[str, Any]:
    depth = len(layers)
    spec = [layers[str(layer)]["dla_img_specific"] for layer in range(1, depth + 1)]
    positive = [max(v, 0.0) for v in spec]
    total = sum(positive)
    running, half = 0.0, None
    for layer, value in enumerate(positive, start=1):
        running += value
        if half is None and running >= 0.5 * total:
            half = layer
    return {
        "dla_img_specific_by_layer": spec,
        "centre": sum(layer * v for layer, v in enumerate(positive, start=1)) / total,
        "early_share": sum(positive[:EARLY]) / total,
        "half_layer": half,
        "total_positive": total,
    }


def word_layers(entry: dict[str, Any], random: dict[str, Any] | None) -> dict[str, Any]:
    """Per readout key: the real and shuffled top-1 at layer 0, the peaks, the first layer
    above shuffled names, the first layer whose excess interval clears the random network's
    peak excess, and the 90% layers of the excess."""
    out = {}
    for key, row in entry.items():
        bar = None if random is None else random[key]["excess_peak"]["value"]
        lower = [ci[0] for ci in row["excess_ci"]]
        above_random = next((i for i, v in enumerate(lower) if bar is not None and v > bar), -1)
        out[key] = {
            "layer0_top1": row["hit"][0],
            "layer0_shuffled": row["hit_shuf"][0],
            "peak_top1": row["hit_peak"]["value"],
            "peak_top1_layer": row["hit_peak"]["layer"],
            "peak_excess": row["excess_peak"]["value"],
            "peak_excess_ci": row["excess_peak"]["ci"],
            "peak_excess_layer": row["excess_peak"]["layer"],
            "first_above_shuffled": row["first_above_shuffled"],
            "random_peak_excess": bar,
            "first_above_random_peak": above_random,
            "excess_own90_layer": row["excess_own90"]["layer"],
            "excess_own90_ci": row["excess_own90"]["ci"],
            "excess_tower90_layer": row.get("excess_tower90", {}).get("layer"),
            "excess_tower90_ci": row.get("excess_tower90", {}).get("ci"),
        }
    return out


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    dla = json.loads((results / "dla/summary.json").read_text())
    words = json.loads((results / "words/word-level.json").read_text())
    models = dla["token_sets"]["content"]["models"]
    out: dict[str, Any] = {
        "reading": {name: reading_profile(m["layers"]) for name, m in models.items()},
        "word_level": {
            name: word_layers(e, words["streams"].get(RANDOM))
            for name, e in words["streams"].items()
        },
        "read_streams": READ_STREAMS,
    }
    (results / "readings.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, r in out["reading"].items():
        print(
            f"{name:14s} centre {r['centre']:.1f} early {r['early_share']:.2f} "
            f"half {r['half_layer']} total {r['total_positive']:.3f}"
        )
    for name, w in out["word_level"].items():
        cells = " ".join(
            f"{k}: rnd>{v['first_above_random_peak']} t90 {v['excess_tower90_layer']} "
            f"pk {v['peak_top1']:.2f}@{v['peak_top1_layer']}"
            for k, v in w.items()
            if k in ("emb/unseen", "text/unseen", "text/nomap")
        )
        print(f"{name:14s} {cells}")


if __name__ == "__main__":
    main()
