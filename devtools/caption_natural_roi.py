"""Fixed-protocol natural-image replication of the synthetic oracle ROI test.

Annotations and geometry exclusions are frozen before generation. These are
oracle regions, not a proposed training method or an automatic region selector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from attention_bridge_common import prepare_backbone_batch
from caption_same_fact_diagnostic import explicit_prefix_ids
from caption_shape_roi import CHECKPOINT, LAYERS, NEW_TOKENS, run_condition
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib

MANIFEST = Path("artifacts/fact-path-manifest-20260921.json")
ANNOTATIONS = [Path(f"artifacts/natural-roi-annotations-{s}-20260922.json") for s in "ab"]
# Visual-only adjudication, before natural-ROI model predictions were generated.
EXCLUSIONS = {
    13: "Sparse plot markers: bounding rectangle predominantly white background.",
    40: "Thin orange ring cannot be reliably isolated at the model patch scale.",
    54: "Thin white glyphs: rectangles predominantly colored background.",
    74: "Thin calligraphy over a photograph cannot be isolated by rectangles.",
    129: "Small distributed dark gauntlets/boots; boxes do not isolate red material.",
    131: "Cape rectangle includes substantial dark armor/body, not isolated red cape.",
    226: "Red door rectangle predominantly contains the brown interior panel.",
}
MIN_PATCHES = 3


def box_mask(batch, boxes):
    """Normalized source boxes -> actual dense NaFlex grid, not sequence order."""
    xy = batch.image_position_ids[0]
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0:
        raise ValueError("expected nonempty (x,y) patch grid")
    w, h = (int(xy[:, a].max()) + 1 for a in (0, 1))
    if len(xy) != w * h or len(xy.unique(dim=0)) != len(xy) or bool((xy < 0).any()):
        raise ValueError("expected dense zero-based integer patch grid")
    centers = (xy.float() + 0.5) / xy.new_tensor([w, h]).float()
    selected = torch.zeros(len(xy), dtype=torch.bool, device=xy.device)
    for x0, y0, x1, y1 in boxes:
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("invalid normalized rectangle")
        selected |= (
            (centers[:, 0] >= x0)
            & (centers[:, 0] < x1)
            & (centers[:, 1] >= y0)
            & (centers[:, 1] < y1)
        )
    positions = batch.image_mask[0].nonzero(as_tuple=True)[0]
    if len(positions) != len(xy):
        raise ValueError("image mask/position mismatch")
    mask = torch.zeros_like(batch.image_mask[0])
    mask[positions] = selected.to(mask.device)
    return mask


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(MANIFEST.read_text())
    annotations = sorted(
        [r for p in ANNOTATIONS for r in json.loads(p.read_text())],
        key=lambda r: r["manifest_index"],
    )
    if len({r["manifest_index"] for r in annotations}) != len(annotations):
        raise ValueError("duplicate annotated facts")
    model, processor, _ = load_model(CHECKPOINT, bf16=True)
    model.eval().requires_grad_(False)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    payload = {
        "complete": False,
        "checkpoint": CHECKPOINT,
        "inputs_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [MANIFEST, *ANNOTATIONS, Path(__file__)]
        },
        "layers": list(LAYERS),
        "new_tokens": NEW_TOKENS,
        "min_patches": MIN_PATCHES,
        "excluded": [],
        "eligible": [],
        "rows": [],
    }
    eligible = []
    # Finish geometry eligibility for ALL cases before making any predictions.
    for annotation in annotations:
        index = annotation["manifest_index"]
        row = manifest["rows"][index]
        if row["split"] != "test" or any(
            row[k] != annotation[k] for k in ("image", "subject", "color")
        ):
            raise ValueError("annotation/manifest disagreement")
        reason = EXCLUSIONS.get(index)
        if annotation["status"] != "usable":
            reason = annotation["reason"]
        if reason:
            payload["excluded"].append({"manifest_index": index, "reason": reason})
            continue
        boxes = annotation["boxes"]
        if index == 419:
            # Keep only unobscured tabletop above the hand (visual-only correction).
            boxes = [[0.05, 0.05, 0.92, 0.20]]
        with Image.open(Path(manifest["image_root"]) / row["image"]) as source:
            image = source.convert("RGB")
        ids, data_args = explicit_prefix_ids(model, processor, row["prefix"])
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
        geometry = SimpleNamespace(
            image_mask=batch.image_mask, image_position_ids=batch.image_position_ids
        )
        own = box_mask(geometry, boxes)
        if int(own.sum()) < MIN_PATCHES:
            payload["excluded"].append(
                {
                    "manifest_index": index,
                    "reason": "fewer than three patch centers",
                    "patches": int(own.sum()),
                }
            )
            continue
        record = {
            "manifest_index": index,
            "boxes": boxes,
            "patches": int(own.sum()),
            "domain": annotation["domain"],
        }
        payload["eligible"].append(record)
        eligible.append((record, row, geometry, own))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    for record, row, geometry, own in eligible:
        candidates = []
        for peer, peer_row, _, _ in eligible:
            if peer_row["image"] == row["image"] and peer_row["color"] != row["color"]:
                alternate = box_mask(geometry, peer["boxes"])
                if not bool((own & alternate).any()):
                    candidates.append((peer["manifest_index"], peer_row["color"], alternate))
        with Image.open(Path(manifest["image_root"]) / row["image"]) as source:
            image = source.convert("RGB")
        conditions = {}
        masks = {
            "baseline": None,
            "baseline_repeat": None,
            "self": geometry.image_mask[0],
            "own_roi": own,
        }
        if candidates:
            masks["other_roi"] = candidates[0][2]
        for name, keys in masks.items():
            conditions[name] = run_condition(model, processor, image, row, keys, manifest["colors"])
        for name in ("baseline_repeat", "self"):
            if (
                conditions[name]["token_ids"] != conditions["baseline"]["token_ids"]
                or conditions[name]["prefill_color_logprobs"]
                != conditions["baseline"]["prefill_color_logprobs"]
            ):
                raise RuntimeError("repeat/self control differs")
        payload["rows"].append(
            {
                **record,
                **row,
                "other_manifest_index": candidates[0][0] if candidates else None,
                "other_color": candidates[0][1] if candidates else None,
                "conditions": conditions,
            }
        )
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(record["manifest_index"], {k: v["text"] for k, v in conditions.items()}, flush=True)
    payload["complete"] = True
    payload["max_cuda_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
