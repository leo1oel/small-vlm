"""Fit C1's b0.5 and b1 insertion maps (devtools/two_pass_split.py) on ImageNet-100.

Source: the first pass's final-norm image rows (what the two-pass splice reads).
Target: the second pass's image rows entering layer b+1 (the residual after layers 1..b
of the committed two-pass path; a text->image cut does not change them). The sink row
(sequence position 0) is left out, as the insertion leaves it in place.

The images and split are the dose-response procedure's: the first 30 training images
of each ImageNet-100 class, 24 to fit and 6 to choose the ridge, plus the first 10
validation images per class as a held-out set no choice touched. Each image is read
with the reference "A photo"; image rows precede the caption and are causal there, so
the text does not change them.

  b0.5  per channel: target mean + target std * (x - source mean) / source std, the
        moments of the 2,400 fit images
  b1    affine ridge [x, 1] W, fitted on the same 2,400 images; the penalty
        (alpha x mean Gram diagonal, intercept unpenalized) is the one of
        {0, 1e-6, ..., 1e-1} with the lowest error on the 600 selection images

Writes <out>/maps.pt (boundary, standardize moments, ridge W) and <out>/maps.json with
the R^2 of every map (b0's RMS rescale too) on the fit, selection and validation rows,
R^2 = 1 - SSE / sum over channels of the partition's centred sum of squares.

  python devtools/two_pass_split_fit.py <checkpoint> <out dir> [--boundary 14] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from caption_gradient_geometry import reference_inputs
from likelihood_suite import imagenet100_classes, imagenet100_train, imagenet100_val
from PIL import Image
from two_pass_split import DEFAULT_BOUNDARY, SecondPassSplit, insert_rows

from vlm.inference.eval import (
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
    set_self_distill_eval_path,
)
from vlm.utils import conversation as conversation_lib

ALPHAS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
PARTS = ("fit", "select", "val")


class Moments:
    """Sufficient statistics of (source, target) rows for every map's error."""

    def __init__(self, dim: int, device: torch.device) -> None:
        f64 = torch.float64
        self.n = 0
        self.xx = torch.zeros(dim + 1, dim + 1, dtype=f64, device=device)
        self.xy = torch.zeros(dim + 1, dim, dtype=f64, device=device)
        self.y_sum = torch.zeros(dim, dtype=f64, device=device)
        self.y_sq = torch.zeros(dim, dtype=f64, device=device)
        self.b0_sse = torch.zeros((), dtype=f64, device=device)

    def add(self, source: torch.Tensor, target: torch.Tensor) -> None:
        x1 = torch.cat([source, torch.ones_like(source[:, :1])], 1).double()
        y = target.double()
        self.n += int(source.shape[0])
        self.xx += x1.T @ x1
        self.xy += x1.T @ y
        self.y_sum += y.sum(0)
        self.y_sq += y.square().sum(0)
        self.b0_sse += (insert_rows("scaled", source, target, None).double() - y).square().sum()

    def sst(self) -> float:
        return float((self.y_sq - self.y_sum.square() / self.n).sum())

    def x_moments(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.xx[-1, :-1] / self.n
        var = torch.diagonal(self.xx)[:-1] / self.n - mean.square()
        return mean, var.clamp_min(1e-12).sqrt()

    def y_moments(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.y_sum / self.n
        var = self.y_sq / self.n - mean.square()
        return mean, var.clamp_min(1e-12).sqrt()

    def sse_channel_affine(self, scale: torch.Tensor, shift: torch.Tensor) -> float:
        """SSE of y_j ~ scale_j x_j + shift_j, from the per-channel sums."""
        sx, sxx = self.xx[-1, :-1], torch.diagonal(self.xx)[:-1]
        sxy = torch.diagonal(self.xy[:-1])
        sse = (
            self.y_sq
            - 2 * scale * sxy
            - 2 * shift * self.y_sum
            + scale.square() * sxx
            + 2 * scale * shift * sx
            + self.n * shift.square()
        )
        return float(sse.sum())

    def sse_linear(self, weight: torch.Tensor) -> float:
        return float(
            self.y_sq.sum() - 2 * (weight * self.xy).sum() + (weight * (self.xx @ weight)).sum()
        )


def solve(xx: torch.Tensor, xy: torch.Tensor, penalty: float) -> torch.Tensor:
    reg = torch.eye(xx.shape[0], dtype=xx.dtype, device=xx.device) * penalty
    reg[-1, -1] = 0.0
    return torch.linalg.solve(xx + reg, xy)


def fit_maps(moments: dict[str, Moments], boundary: int) -> tuple[dict[str, Any], dict[str, Any]]:
    fit, select = moments["fit"], moments["select"]
    x_mean, x_std = fit.x_moments()
    y_mean, y_std = fit.y_moments()
    scale = y_std / x_std
    shift = y_mean - scale * x_mean
    scale_diag = float(torch.diagonal(fit.xx)[:-1].mean())
    by_alpha = []
    for alpha in ALPHAS:
        try:
            weight = solve(fit.xx, fit.xy, alpha * scale_diag)
            by_alpha.append(select.sse_linear(weight))
        except RuntimeError:
            by_alpha.append(float("inf"))
    best = min(range(len(ALPHAS)), key=by_alpha.__getitem__)
    ridge = solve(fit.xx, fit.xy, ALPHAS[best] * scale_diag)
    report: dict[str, Any] = {
        "boundary": boundary,
        "rows": {part: m.n for part, m in moments.items()},
        "ridge_alpha": ALPHAS[best],
        "ridge_selection_r2_by_alpha": {
            str(a): 1.0 - sse / select.sst() for a, sse in zip(ALPHAS, by_alpha, strict=True)
        },
        "r2": {},
    }
    for part, m in moments.items():
        sst = m.sst()
        report["r2"][part] = {
            "b0": 1.0 - float(m.b0_sse) / sst,
            "b0.5": 1.0 - m.sse_channel_affine(scale, shift) / sst,
            "b1": 1.0 - m.sse_linear(ridge) / sst,
        }
    maps = {
        "boundary": boundary,
        "standardize": {
            "source_mean": x_mean.float().cpu(),
            "source_std": x_std.float().cpu(),
            "target_mean": y_mean.float().cpu(),
            "target_std": y_std.float().cpu(),
        },
        "ridge": ridge.float().cpu(),
    }
    return maps, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--boundary", type=int, default=DEFAULT_BOUNDARY)
    parser.add_argument("--train-per-class", type=int, default=30)
    parser.add_argument("--select-per-class", type=int, default=6)
    parser.add_argument("--val-per-class", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="images per partition (smoke)")
    args = parser.parse_args()
    root = Path(os.environ.get("VLM_IMAGENET", "/gpfs/datasets/imagenet"))
    torch.backends.cuda.matmul.allow_tf32 = False
    model, processor, info = load_model(str(args.checkpoint), bf16=True)
    model.eval()
    if resolve_conv_mode(model.config, pretrained=str(args.checkpoint)) != "plain":
        raise ValueError("expected the plain caption layout")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    set_self_distill_eval_path(model, "two_pass")
    classes = imagenet100_classes(root)
    train = imagenet100_train(root, classes, args.train_per_class)
    keep = args.train_per_class - args.select_per_class
    work = [
        (s, "fit" if index % args.train_per_class < keep else "select")
        for index, s in enumerate(train)
    ]
    work += [(s, "val") for s in imagenet100_val(root, classes, args.val_per_class)]
    if args.limit:
        work = [w for part in PARTS for w in [x for x in work if x[1] == part][: args.limit]]
    dim = int(model.config.hidden_size)
    device = next(model.parameters()).device
    moments = {part: Moments(dim, device) for part in PARTS}
    current: list[str] = []
    probe = SecondPassSplit(
        model,
        "full",
        boundary=args.boundary,
        recorder=lambda source, target: moments[current[0]].add(source, target),
    ).install()
    input_ids, labels, data_args = reference_inputs(model, processor, "A photo")
    start = time.time()
    try:
        for index, (sample, part) in enumerate(work):
            with Image.open(root / sample["image"]) as handle:
                image = handle.convert("RGB")
            current[:] = [part]
            with (
                torch.inference_mode(),
                torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
            ):
                media = prepare_media_inputs(model, processor, [image], [], data_args)
                batch = prepare_backbone_batch(
                    model, input_ids, torch.ones_like(input_ids), labels, media
                )
                before = moments[part].n
                run_prepared_backbone(model, batch)
            if moments[part].n == before:
                raise RuntimeError("the second pass did not reach the boundary layer")
            if (index + 1) % 200 == 0 or index + 1 == len(work):
                print(f"[fit] {index + 1}/{len(work)} ({time.time() - start:.0f}s)", flush=True)
    finally:
        probe.remove()
    maps, report = fit_maps(moments, args.boundary)
    report.update(
        checkpoint=str(args.checkpoint.resolve()),
        model_info=info,
        images={part: sum(1 for _, p in work if p == part) for part in PARTS},
        reference="A photo",
        sink_excluded=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(maps, args.out / "maps.pt")
    (args.out / "maps.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["r2"], indent=2), f"alpha {report['ridge_alpha']}", flush=True)


if __name__ == "__main__":
    main()
