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
the first layer reaching 90% of the stream's own peak and of the tower's layer-0 level,
for each target and readout of word-level.json, top-1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EARLY = 14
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


def word_layers(entry: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, row in entry.items():
        out[key] = {
            "layer0_top1": row["top1"][0],
            "peak_top1": row["top1_peak"]["value"],
            "peak_layer": row["top1_peak"]["layer"],
            "own90_layer": row["top1_own90"]["layer"],
            "own90_ci": row["top1_own90"]["ci"],
            "tower90_layer": row.get("top1_tower90", {}).get("layer"),
            "tower90_ci": row.get("top1_tower90", {}).get("ci"),
        }
    return out


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    dla = json.loads((results / "dla/summary.json").read_text())
    words = json.loads((results / "words/word-level.json").read_text())
    models = dla["token_sets"]["content"]["models"]
    out: dict[str, Any] = {
        "reading": {name: reading_profile(m["layers"]) for name, m in models.items()},
        "word_level": {name: word_layers(e) for name, e in words["streams"].items()},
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
            f"{k}: {v['own90_layer']}/{v['tower90_layer']} peak {v['peak_top1']:.2f}@{v['peak_layer']}"
            for k, v in w.items()
        )
        print(f"{name:14s} {cells}")


if __name__ == "__main__":
    main()
