"""Per-layer skip cost of the LM-pass image rows, and how routed arms compare with it (SMA-61).

  probe <checkpoint> <eval_dir> <output> [--limit N] [--static-curve]
      For each image of a held-out caption set (COCO-1000) and its reference caption,
      the caption-token NLL (EOS excluded, COCO-1000's primary metric) of:
        base      the checkpoint's own inference forward;
        skip_l    every image row skipped at LM layer l (out of that layer's keys and
                  values, no update: what a gate at most 0.5 does), the other layers
                  routed as the checkpoint routes them;
        skip_all  every layer skipped at once;
        static_m  with --static-curve, the m layers of lowest mean skip_l skipped
                  together, m = 1..L: the per-layer allocation chosen from the skip
                  costs, without training, at keep fraction (L - m) / L; each image's
                  NLL sums for m = 1..L are written as static_per_image, aligned with
                  per_image, so compare can pair Delta - S(k) image by image.
      Each is reported in nats per caption token above base, token-weighted over the
      images. A checkpoint without an image router (X-dist) gets a pass-through hard
      router whose gates are exactly 1, so its base is X-dist's own forward, and its
      skip costs say where X-dist's image rows need LM-pass depth.

  compare --ceiling <probe.json> --reference <coco1000.json> --arm NAME=<coco1000.json> ...
      The ceiling (X-dist's probe) against the reference's tier-A scores (the anchor:
      both score the same model), then for each routed arm: its caption NLL minus the
      reference's (paired image bootstrap), its mean inference keep with the image KV
      and prefill it implies, Spearman rho between its per-layer keep and the ceiling's
      skip cost, the costly layers (skip cost above 0.01 nats) it keeps (keep above
      0.5), and the ceiling's static curve at its keep fraction, S(k). A ceiling with
      static_per_image also gives Delta - S(k) a paired image bootstrap: each image's
      static excess at k (its curve, interpolated as S is) is added to the reference's
      NLL, so the interval is the arm's NLL minus X-dist's with its cheapest layers
      skipped at the arm's keep.

The probe needs a GPU (devtools/image_router_probe.slurm); compare is numpy only.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# A router bias this large saturates a gate at exactly 0 or 1 in fp32 and bf16.
SKIP_BIAS = 1e4
# Skip cost (nats per caption token) above which a layer counts as costly to skip.
COSTLY = 0.01


def attach_router(model: Any) -> tuple[Any, bool]:
    """The model's image router, or for a model without one a pass-through hard router
    (gates exactly 1, no key bias) installed on its LM layers; and whether it was added."""
    router = getattr(model.model, "image_depth_router", None)
    if router is not None:
        return router, False
    from vlm.models.modeling_vlm import install_image_depth_router

    config = model.config
    config.image_depth_router = True
    config.image_depth_router_gating = "hard"
    config.image_depth_router_init_bias = SKIP_BIAS
    install_image_depth_router(model.model, config)
    router = model.model.image_depth_router
    router.to(device=next(model.model.parameters()).device)
    router.train(model.training)
    return router, True


@contextlib.contextmanager
def skipped(router: Any, layers: Sequence[int]) -> Iterator[None]:
    """Route every image row out of ``layers`` (0-based) for the duration."""
    import torch

    saved = router.bias.detach().clone()
    with torch.no_grad():
        for layer in layers:
            router.bias[layer] = -SKIP_BIAS
    try:
        yield
    finally:
        with torch.no_grad():
            router.bias.copy_(saved)


@contextlib.contextmanager
def paused(router: Any) -> Iterator[None]:
    """Keep the router's keep statistics to the base forwards."""
    record = router.record
    router.record = None
    try:
        yield
    finally:
        router.record = record


Score = Callable[[], tuple[float, int]]


def probe_image(score: Score, router: Any) -> dict[str, Any]:
    """One image's base NLL sum and token count, and its NLL sum with each layer and
    with every layer skipped. ``score`` runs the checkpoint on the image."""
    base, tokens = score()
    with paused(router):
        skip = []
        for layer in range(router.num_layers):
            with skipped(router, [layer]):
                skip.append(score()[0])
        with skipped(router, range(router.num_layers)):
            skip_all = score()[0]
    return {"tokens": tokens, "base": base, "skip": skip, "skip_all": skip_all}


def static_image(score: Score, router: Any, order: Sequence[int]) -> list[float]:
    """One image's NLL sum with the first m layers of ``order`` skipped, m = 1..L."""
    sums = []
    with paused(router):
        for count in range(1, len(order) + 1):
            with skipped(router, order[:count]):
                sums.append(score()[0])
    return sums


def summarize(images: Sequence[dict[str, Any]], num_layers: int) -> dict[str, Any]:
    """Token-weighted NLL per caption token, and each condition's excess over base."""
    tokens = float(sum(image["tokens"] for image in images))
    base = sum(image["base"] for image in images)
    skip = [
        (sum(image["skip"][layer] for image in images) - base) / tokens
        for layer in range(num_layers)
    ]
    return {
        "images": len(images),
        "tokens": tokens,
        "base_nll": base / tokens,
        "skip": skip,
        "skip_all": (sum(image["skip_all"] for image in images) - base) / tokens,
    }


def cheapest_first(skip: Sequence[float]) -> list[int]:
    """Layers (0-based) from the lowest skip cost to the highest, ties by layer."""
    return sorted(range(len(skip)), key=lambda layer: (skip[layer], layer))


def static_curve(
    images: Sequence[dict[str, Any]], static: Sequence[Sequence[float]], order: Sequence[int]
) -> list[dict[str, Any]]:
    tokens = float(sum(image["tokens"] for image in images))
    base = sum(image["base"] for image in images)
    total = len(order)
    return [
        {
            "skipped": count,
            "layers": sorted(layer + 1 for layer in order[:count]),
            "keep": (total - count) / total,
            "delta": (sum(sums[count - 1] for sums in static) - base) / tokens,
        }
        for count in range(1, total + 1)
    ]


def caption_nll(targets: Sequence[int], losses: np.ndarray, eos_token_id: int) -> tuple[float, int]:
    """Sum and count of a caption's per-token NLL without its final EOS target."""
    if len(targets) and targets[-1] == eos_token_id:
        losses = losses[:-1]
    return float(np.sum(losses)), len(losses)


def run_probe(args: argparse.Namespace) -> None:
    import torch
    from caption_gradient_geometry import reference_inputs
    from caption_visual_credit_map import score_condition, sha256
    from PIL import Image

    from vlm.inference.eval import load_model, resolve_conv_mode
    from vlm.utils import conversation as conversation_lib

    manifest = json.loads((args.eval_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.limit]
    # bf16, as tier A scores COCO-1000 (paper_heldout_score.py).
    model, processor, _ = load_model(str(args.checkpoint), bf16=True)
    mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if mode != "plain":
        raise ValueError(f"expected the plain caption layout, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    model.eval()
    router, pass_through = attach_router(model)
    eos_token_id = processor.tokenizer.eos_token_id
    layers = router.num_layers

    def scorer(sample: dict[str, Any]) -> tuple[Score, Any]:
        with Image.open(args.eval_dir / sample["image"]) as handle:
            image = handle.convert("RGB")
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])

        def score() -> tuple[float, int]:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                targets, losses = score_condition(
                    model, processor, image, input_ids, labels, data_args, 128
                )
            return caption_nll(targets, losses, eos_token_id)

        return score, image

    start = time.time()
    router.start_recording()
    images = []
    for index, sample in enumerate(samples):
        score, _ = scorer(sample)
        images.append({"key": sample["key"], **probe_image(score, router)})
        if (index + 1) % 20 == 0:
            print(f"skip {index + 1}/{len(samples)} {time.time() - start:.0f}s", flush=True)
    keep = router.summary()
    out: dict[str, Any] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_config_sha256": sha256(args.checkpoint / "config.json"),
        "manifest_sha256": sha256(args.eval_dir / "manifest.json"),
        "pass_through_router": pass_through,
        "layers": layers,
        "sdpa_backend": "math",
        "precision": "bf16",
        "nll": "caption tokens, EOS excluded",
        **summarize(images, layers),
        "keep_fraction_per_layer": keep["keep_fraction_per_layer"],
        "mean_keep_fraction": keep["mean_keep_fraction"],
    }
    if args.static_curve:
        order = cheapest_first(out["skip"])
        static = []
        for index, sample in enumerate(samples):
            score, _ = scorer(sample)
            static.append(static_image(score, router, order))
            if (index + 1) % 20 == 0:
                print(f"static {index + 1}/{len(samples)} {time.time() - start:.0f}s", flush=True)
        out["static_order"] = [layer + 1 for layer in order]
        out["static_curve"] = static_curve(images, static, order)
        out["static_per_image"] = [
            {"key": image["key"], "static": sums}
            for image, sums in zip(images, static, strict=True)
        ]
    out["per_image"] = images
    out["seconds"] = time.time() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_image"}, indent=1))


def _load(path: Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rank correlation, ties at their mean rank."""

    def ranks(values: Sequence[float]) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        order = np.argsort(values, kind="stable")
        out = np.empty(len(values))
        position = 0
        while position < len(values):
            end = position
            while end + 1 < len(values) and values[order[end + 1]] == values[order[position]]:
                end += 1
            out[order[position : end + 1]] = (position + end) / 2.0
            position = end + 1
        return out

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def static_at(curve: Sequence[dict[str, Any]], keep: float) -> float:
    """The static curve's excess NLL at ``keep``, linear between its points; keeping
    every layer costs 0."""
    points = sorted([(1.0, 0.0)] + [(point["keep"], point["delta"]) for point in curve])
    keeps = np.asarray([p[0] for p in points])
    deltas = np.asarray([p[1] for p in points])
    return float(np.interp(keep, keeps, deltas))


def static_excess_at(
    images: Sequence[dict[str, Any]],
    static: Sequence[dict[str, Any]],
    curve: Sequence[dict[str, Any]],
    keep: float,
) -> dict[str, tuple[float, int]]:
    """Each image's static-curve excess NLL sum at ``keep`` and its token count, by key,
    interpolated between the curve's points as ``static_at`` does, so the token-weighted
    mean over the images is ``static_at(curve, keep)``."""
    if len(static) != len(images):
        raise ValueError("static_per_image does not align with per_image")
    keeps = [1.0] + [float(point["keep"]) for point in curve]
    order = np.argsort(keeps, kind="stable")
    out = {}
    for image, entry in zip(images, static, strict=True):
        if entry["key"] != image["key"] or len(entry["static"]) != len(curve):
            raise ValueError(f"static_per_image does not align with per_image at {image['key']}")
        excess = [0.0] + [float(value) - float(image["base"]) for value in entry["static"]]
        value = np.interp(keep, np.asarray(keeps)[order], np.asarray(excess)[order])
        out[image["key"]] = (float(value), int(image["tokens"]))
    return out


def anchor(ceiling: dict[str, Any], reference: dict[str, np.ndarray]) -> dict[str, Any]:
    """The probe's base NLL per image against the reference's tier-A scores."""
    rows = {key: index for index, key in enumerate(reference["keys"])}
    shared = [image for image in ceiling["per_image"] if image["key"] in rows]
    if not shared:
        raise ValueError("the ceiling probe and the reference share no image")
    probe = np.asarray([image["base"] / image["tokens"] for image in shared])
    tier_a = np.asarray(
        [
            reference["caption_nll"][rows[image["key"]], 0]
            / reference["caption_tokens"][rows[image["key"]]]
            for image in shared
        ]
    )
    weights = np.asarray([image["tokens"] for image in shared], dtype=np.float64)
    return {
        "images": len(shared),
        "probe_nll": float((probe * weights).sum() / weights.sum()),
        "reference_nll": float((tier_a * weights).sum() / weights.sum()),
        "max_abs_image_difference": float(np.abs(probe - tier_a).max()),
    }


def compare_arm(
    ceiling: dict[str, Any],
    reference: dict[str, np.ndarray],
    scores: dict[str, Any],
    rows: dict[str, np.ndarray],
) -> dict[str, Any]:
    from eval_stats import _align, paired_ratio_difference

    router = scores.get("image_depth_router")
    if not router:
        raise ValueError("the arm's coco1000.json has no image_depth_router summary")
    keep = [float(value) for value in router["keep_fraction_per_layer"]]
    skip = ceiling["skip"]
    if len(keep) != len(skip):
        raise ValueError(f"{len(keep)} routed layers against {len(skip)} probed layers")
    ia, ib = _align(reference["keys"], rows["keys"])
    difference = paired_ratio_difference(
        reference["caption_nll"][ia, 0],
        reference["caption_tokens"][ia],
        rows["caption_nll"][ib, 0],
        rows["caption_tokens"][ib],
    )
    costly = [layer + 1 for layer, cost in enumerate(skip) if cost > COSTLY]
    kept = [layer + 1 for layer, value in enumerate(keep) if value > 0.5]
    mean_keep = float(router["mean_keep_fraction"])
    out: dict[str, Any] = {
        "nll_minus_reference": difference,
        "mean_keep": mean_keep,
        "image_kv_fraction": float(router["image_kv_fraction"]),
        "image_prefill_passes": float(router["image_prefill_passes"]),
        "keep_fraction_per_layer": keep,
        "rho_keep_skip": spearman(keep, skip),
        "layers_kept": kept,
        "costly_layers": costly,
        "costly_kept": len(set(costly) & set(kept)),
    }
    if "static_curve" in ceiling:
        static = static_at(ceiling["static_curve"], mean_keep)
        out["static_ceiling_at_keep"] = static
        out["nll_minus_reference_minus_static"] = difference["difference"] - static
        if "static_per_image" in ceiling:
            excess = static_excess_at(
                ceiling["per_image"],
                ceiling["static_per_image"],
                ceiling["static_curve"],
                mean_keep,
            )
            keys = reference["keys"][ia]
            missing = [str(key) for key in keys if key not in excess]
            if missing:
                raise ValueError(
                    f"the ceiling probe lacks {len(missing)} images, e.g. {missing[0]}"
                )
            tokens = reference["caption_tokens"][ia]
            probe_tokens = np.asarray([excess[key][1] for key in keys], dtype=np.float64)
            if not np.array_equal(probe_tokens, tokens):
                raise ValueError(
                    "the ceiling probe and the reference count caption tokens differently"
                )
            # The reference with its cheapest layers skipped at the arm's keep, image by image.
            static_reference = reference["caption_nll"][ia, 0] + np.asarray(
                [excess[key][0] for key in keys]
            )
            out["nll_minus_reference_minus_static_paired"] = paired_ratio_difference(
                static_reference, tokens, rows["caption_nll"][ib, 0], rows["caption_tokens"][ib]
            )
    return out


def run_compare(args: argparse.Namespace) -> None:
    from eval_stats import coco1000_rows

    ceiling = _load(args.ceiling)
    reference = coco1000_rows(args.reference)
    out: dict[str, Any] = {
        "ceiling": {
            key: ceiling[key]
            for key in (
                "checkpoint",
                "images",
                "base_nll",
                "skip",
                "skip_all",
                "static_order",
                "static_curve",
            )
            if key in ceiling
        },
        "costly_threshold": COSTLY,
        "anchor": anchor(ceiling, reference),
        "arms": {},
    }
    for entry in args.arm:
        name, _, path = entry.partition("=")
        if not path:
            raise ValueError(f"--arm takes NAME=<coco1000.json>, got {entry!r}")
        scores = _load(Path(path))
        out["arms"][name] = compare_arm(ceiling, reference, scores, coco1000_rows(Path(path)))
    text = json.dumps(out, indent=1) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe", help="per-layer skip cost of one checkpoint (GPU)")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("eval_dir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int, help="only the first n images")
    p.add_argument(
        "--static-curve", action="store_true", help="also skip the cheapest m layers together"
    )
    p = sub.add_parser("compare", help="routed arms against the ceiling probe")
    p.add_argument("--ceiling", type=Path, required=True, help="the X-dist probe's JSON")
    p.add_argument(
        "--reference", type=Path, required=True, help="the X-dist tier-A coco1000.json[.gz]"
    )
    p.add_argument("--arm", action="append", default=[], help="NAME=<coco1000.json[.gz]>")
    p.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "probe":
        run_probe(args)
    else:
        run_compare(args)


if __name__ == "__main__":
    main()
