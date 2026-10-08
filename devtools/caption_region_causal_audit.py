"""Read-only, source-pixel causal attribution audit for caption content words.

The manifest is deliberately explicit: each sample has ``image``, ``reference`` and
``regions`` (category plus COCO segmentation and/or bbox).  Interventions happen on
the PIL source image *before* each checkpoint's own processor.  Thus native and
encoder-backed geometry need not be guessed or equated.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from caption_cross_model_intervention import prepare_batch
from caption_visual_evidence_diagnostic import query_log_probs
from PIL import Image, ImageDraw

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


def bbox_mask(size: tuple[int, int], bbox: Iterable[float]) -> np.ndarray:
    w, h = size
    x, y, bw, bh = (float(v) for v in bbox)
    out = np.zeros((h, w), dtype=bool)
    x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
    x1, y1 = min(w, math.ceil(x + bw)), min(h, math.ceil(y + bh))
    out[y0:y1, x0:x1] = True
    return out


def region_mask(size: tuple[int, int], region: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Rasterize COCO polygons/uncompressed RLE, with bbox fallback."""
    w, h = size
    segmentation = region.get("segmentation")
    if isinstance(segmentation, list) and segmentation:
        canvas = Image.new("1", size)
        draw = ImageDraw.Draw(canvas)
        for polygon in segmentation:
            if len(polygon) >= 6:
                draw.polygon(list(zip(polygon[::2], polygon[1::2], strict=True)), fill=1)
        mask = np.asarray(canvas, dtype=bool)
        if mask.any():
            return mask, "instance_polygon"
    if isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        counts = segmentation["counts"]
        flat = np.zeros(w * h, dtype=bool)
        cursor, value = 0, False
        for count in counts:
            end = min(flat.size, cursor + int(count))
            if value:
                flat[cursor:end] = True
            cursor, value = end, not value
        mask = flat.reshape((h, w), order="F")
        if mask.any():
            return mask, "instance_rle"
    return bbox_mask(size, region["bbox"]), "bbox_fallback"


def matched_random_mask(
    shape: tuple[int, int], area: int, forbidden: np.ndarray, seed: int
) -> np.ndarray:
    """Deterministically translate the GT shape, preserving its exact area."""
    del area
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(forbidden)
    if not len(xs):
        raise ValueError("matched random control requires a non-empty GT mask")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = forbidden[y0:y1, x0:x1]
    candidates = [
        (y, x)
        for y in range(shape[0] - crop.shape[0] + 1)
        for x in range(shape[1] - crop.shape[1] + 1)
    ]
    rng.shuffle(candidates)
    best: np.ndarray | None = None
    best_overlap = math.inf
    for y, x in candidates:
        candidate = np.zeros(shape, dtype=bool)
        candidate[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
        overlap = int((candidate & forbidden).sum())
        if overlap < best_overlap:
            best, best_overlap = candidate, overlap
        if overlap == 0:
            return candidate
    if best is None:
        raise RuntimeError("could not construct matched-shape random control")
    return best


def apply_mask(image: Image.Image, mask: np.ndarray, preserve: bool = False) -> Image.Image:
    pixels = np.asarray(image.convert("RGB")).copy()
    gray = np.full_like(pixels, 127)
    use = ~mask if preserve else mask
    pixels[use] = gray[use]
    return Image.fromarray(pixels)


def sliding_masks(shape: tuple[int, int], side_fraction: float = 0.25) -> list[np.ndarray]:
    h, w = shape
    ph, pw = max(1, round(h * side_fraction)), max(1, round(w * side_fraction))
    ys = sorted(set([0, max(0, (h - ph) // 2), max(0, h - ph)]))
    xs = sorted(set([0, max(0, (w - pw) // 2), max(0, w - pw)]))
    out = []
    for y in ys:
        for x in xs:
            mask = np.zeros(shape, dtype=bool)
            mask[y : y + ph, x : x + pw] = True
            out.append(mask)
    return out


def word_subtoken_spans(tokenizer: Any, caption: str) -> list[dict[str, Any]]:
    """Content word -> caption-token span using tokenizer offset provenance."""
    encoded = tokenizer(caption, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    ids = encoded["input_ids"]
    spans = []
    for match in WORD_RE.finditer(caption):
        indexes = [i for i, (a, b) in enumerate(offsets) if b > match.start() and a < match.end()]
        if indexes:
            spans.append(
                {
                    "word": match.group().lower(),
                    "chars": [match.start(), match.end()],
                    "caption_token_span": [indexes[0], indexes[-1] + 1],
                    "token_ids": ids[indexes[0] : indexes[-1] + 1],
                }
            )
    return spans


def aggregate_effects(pairs: list[dict[str, Any]], bootstrap: int, seed: int) -> dict[str, Any]:
    values = np.asarray([p["delta_region"] for p in pairs], dtype=float)
    if not len(values):
        return {"n_image_word_pairs": 0}
    rng = np.random.default_rng(seed)
    means = np.asarray(
        [rng.choice(values, len(values), replace=True).mean() for _ in range(bootstrap)]
    )
    pointing = np.asarray([p["pointing_hit"] for p in pairs], dtype=float)
    mass = np.asarray([p["effect_mass"] for p in pairs], dtype=float)
    return {
        "n_image_word_pairs": len(values),
        "mean_delta_region": float(values.mean()),
        "bootstrap_unit": "image-word pair",
        "bootstrap_replicates": bootstrap,
        "delta_region_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "pointing_game": float(pointing.mean()),
        "effect_mass": float(mass.mean()),
    }


def _score(
    model: Any, processor: Any, image: Image.Image, caption: str
) -> tuple[list[int], np.ndarray]:
    batch, _, _ = prepare_batch(model, processor, image, caption, 128)
    if batch.labels is None or batch.labels.shape[0] != 1:
        raise ValueError("region causal audit requires one labeled sample")
    ignore = int(getattr(model.config, "ignore_index", -100))
    shifted = torch.nn.functional.pad(batch.labels, (0, 1), value=ignore)[..., 1:]
    valid = shifted[0].ne(ignore) & batch.valid_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    targets = shifted[0, positions]
    if positions.numel() == 0:
        raise ValueError("reference caption produced no supervised queries")
    logp = query_log_probs(model, batch, positions)
    return targets.tolist(), logp.gather(1, targets[:, None]).squeeze(1).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260826)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    samples = manifest["samples"]
    base_manifest_path = manifest.get("provenance", {}).get("base_manifest")
    if any("reference" not in sample for sample in samples):
        if not base_manifest_path:
            raise ValueError("samples omit references and provenance.base_manifest is missing")
        base_samples = {
            str(row["key"]): row
            for row in json.loads(Path(base_manifest_path).read_text()).get("samples", [])
        }
        for sample in samples:
            base = base_samples.get(str(sample["key"]))
            if base is None:
                raise ValueError(f"{sample['key']}: absent from provenance.base_manifest")
            sample["reference"] = base["reference"]
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    result: dict[str, Any] = {
        "protocol": {
            "primary": "logp(intact)-logp(GT-region-ablated)",
            "teacher_forcing": "labels shifted one position by caption_queries",
            "intervention_space": "source RGB pixels before checkpoint-owned preprocessing",
            "manifest": str(args.manifest.resolve()),
            "manifest_provenance": manifest.get("provenance"),
            "matched_control": "deterministic translated copy of the exact GT mask; minimum-overlap fallback",
            "occlusion_fill": "RGB(127,127,127)",
        },
        "models": {},
    }
    for spec in args.checkpoint:
        label, path = spec.split("=", 1)
        model, processor, info = load_model(path, bf16=True)
        pairs = []
        for si, sample in enumerate(samples):
            image = Image.open(args.manifest.parent / sample["image"]).convert("RGB")
            spans = word_subtoken_spans(processor.tokenizer, sample["reference"])
            intact_ids, intact = _score(model, processor, image, sample["reference"])
            caption_ids = processor.tokenizer(sample["reference"], add_special_tokens=False)[
                "input_ids"
            ]
            # _score truncates long captions to 128 targets. A non-truncated
            # legacy plain caption may also merge final punctuation with its
            # appended newline. The scored prefix itself must match exactly.
            if intact_ids != caption_ids[: len(intact_ids)]:
                raise RuntimeError(
                    f"{sample['key']}: teacher-forced targets do not begin with caption tokens"
                )
            gray = _score(
                model, processor, Image.new("RGB", image.size, (127, 127, 127)), sample["reference"]
            )[1]
            shuffled = (
                _score(
                    model,
                    processor,
                    Image.open(args.manifest.parent / samples[(si + 1) % len(samples)]["image"])
                    .convert("RGB")
                    .resize(image.size),
                    sample["reference"],
                )[1]
                if len(samples) > 1
                else None
            )
            for region in sample.get("regions", []):
                aliases = {x.lower() for x in region.get("target_words", region.get("aliases", []))}
                scored_words: set[str] = set()
                for span in spans:
                    if span["word"] not in aliases:
                        continue
                    if span["word"] in scored_words:
                        continue
                    scored_words.add(span["word"])
                    mask, source = region_mask(image.size, region)
                    ablated = _score(
                        model, processor, apply_mask(image, mask), sample["reference"]
                    )[1]
                    preserved = _score(
                        model, processor, apply_mask(image, mask, True), sample["reference"]
                    )[1]
                    random_mask = matched_random_mask(
                        mask.shape, int(mask.sum()), mask, args.seed + si
                    )
                    random_score = _score(
                        model, processor, apply_mask(image, random_mask), sample["reference"]
                    )[1]
                    patch_scores = [
                        _score(model, processor, apply_mask(image, m), sample["reference"])[1]
                        for m in sliding_masks(mask.shape)
                    ]
                    # Use the offset-derived occurrence, not the first matching
                    # ID subsequence: repeated words must score their own span.
                    token_ids = span["token_ids"]
                    a, b = span["caption_token_span"]
                    if intact_ids[a:b] != token_ids:
                        raise RuntimeError(
                            f"{sample['key']}:{span['word']} shifted target span mismatch"
                        )
                    patch_effect = np.asarray(
                        [float((intact[a:b] - x[a:b]).sum()) for x in patch_scores]
                    )
                    gt_effect = float((intact[a:b] - ablated[a:b]).sum())
                    positive = np.maximum(patch_effect, 0)
                    # A patch is a GT hit when at least half its pixels overlap GT.
                    p_masks = sliding_masks(mask.shape)
                    overlaps = np.asarray([(m & mask).sum() / max(1, m.sum()) for m in p_masks])
                    pairs.append(
                        {
                            "key": sample["key"],
                            **span,
                            "region_category": region["category"],
                            "region_source": source,
                            "region_area_fraction": float(mask.mean()),
                            "supervised_query_span": [a, b],
                            "shifted_target_ids": intact_ids[a:b],
                            "sequence_logp_intact": float(intact[a:b].sum()),
                            "delta_region": gt_effect,
                            "delta_whole_gray": float((intact[a:b] - gray[a:b]).sum()),
                            "delta_shuffled": None
                            if shuffled is None
                            else float((intact[a:b] - shuffled[a:b]).sum()),
                            "delta_region_preserved_vs_gray": float(
                                (preserved[a:b] - gray[a:b]).sum()
                            ),
                            "delta_matched_random": float((intact[a:b] - random_score[a:b]).sum()),
                            "pointing_hit": bool(overlaps[int(patch_effect.argmax())] >= 0.5),
                            "effect_mass": float(
                                positive[overlaps > 0].sum() / max(1e-12, positive.sum())
                            ),
                            "sliding_patch_deltas": patch_effect.tolist(),
                        }
                    )
        result["models"][label] = {
            "checkpoint": str(Path(path).resolve()),
            "model_info": info,
            "pairs": pairs,
            "summary": aggregate_effects(pairs, args.bootstrap, args.seed),
        }
        if not pairs:
            raise RuntimeError(f"{label}: no manifest target word matched a scored caption span")
        del model
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
