"""PT1/PT2 step-0 summary: per arm and init, ReCap-256 image - text-only and shuffled -
correct CE per token with image-bootstrap intervals, PORTAL - baseline paired, and the
first-layer inputs' omega and kappa.

  python experiments/2026-10-14-p0-portal-step0-tests/summarize.py <ROOT> <arm>...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from eval_stats import paired_ratio_difference, ratio_bootstrap, recap_rows


def ci(value: dict[str, Any]) -> str:
    if "difference" in value:
        point, (low, high) = value["difference"], value["ci95"]
    else:
        point = value["value"][0] if isinstance(value["value"], list) else value["value"]
        low, high = (x[0] if isinstance(x, list) else x for x in value["ci95"])
    return f"{point:+.3f} [{low:+.3f}, {high:+.3f}]"


def arm_rows(root: Path, arm: str) -> dict[str, Any]:
    rows = {
        init: recap_rows(root / f"{arm}-{init}" / "recap256.jsonl")
        for init in ("baseline", "portal")
    }
    if not np.array_equal(rows["baseline"]["keys"], rows["portal"]["keys"]):
        raise ValueError(f"{arm}: the two inits were scored on other images")
    out: dict[str, Any] = {}
    for init, r in rows.items():
        geometry = json.loads((root / f"{arm}-{init}" / "geometry.json").read_text())
        l00 = geometry["per_layer"]["L00"]["dispersion_image"]
        out[init] = {
            "image_minus_text_only": ratio_bootstrap(r["image"] - r["text_only"], r["tokens"]),
            "shuffled_minus_image": ratio_bootstrap(r["shuffled"] - r["image"], r["tokens"]),
            "nll_image": ratio_bootstrap(r["image"], r["tokens"]),
            "nll_text_only": ratio_bootstrap(r["text_only"], r["tokens"]),
            "l00_omega": l00["omega"],
            "l00_kappa": l00["kappa"],
            "embedding_omega": geometry["input_embedding_reference"]["omega"],
            "embedding_kappa": geometry["input_embedding_reference"]["kappa"],
        }
    b, p = rows["baseline"], rows["portal"]
    out["portal_minus_baseline"] = paired_ratio_difference(
        b["image"] - b["text_only"], b["tokens"], p["image"] - p["text_only"], p["tokens"]
    )
    low = out["portal"]["image_minus_text_only"]["ci95"][0]
    low = low[0] if isinstance(low, list) else low
    improves = out["portal_minus_baseline"]["ci95"][1] < 0
    out["enters_full_test"] = bool(low <= 0 and improves)
    return out


def main() -> None:
    root, arms = Path(sys.argv[1]), sys.argv[2:]
    result = {arm: arm_rows(root, arm) for arm in arms}
    lines = [
        "| Arm | Init | image - text-only | shuffled - image | L00 omega / kappa (embeddings) | PORTAL - baseline | Enters full test |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, out in result.items():
        for init in ("baseline", "portal"):
            row = out[init]
            delta = ci(out["portal_minus_baseline"]) if init == "portal" else ""
            enters = ("yes" if out["enters_full_test"] else "no") if init == "portal" else ""
            lines.append(
                f"| {arm} | {init} | {ci(row['image_minus_text_only'])} | {ci(row['shuffled_minus_image'])} "
                f"| {row['l00_omega']:.3f} / {row['l00_kappa']:.3f} ({row['embedding_omega']:.3f} / "
                f"{row['embedding_kappa']:.3f}) | {delta} | {enters} |"
            )
    (root / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
