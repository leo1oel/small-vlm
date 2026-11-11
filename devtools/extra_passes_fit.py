"""Fit the ridge maps of the extra-pass conditions (devtools/extra_passes.py) on ImageNet-100.

Per schedule (e, t, ...): source is the last extra pass's final-norm image rows, target
pass 1's final-norm image rows, which the committed splice reads; the map takes the extra
passes' output back into the space the reading pass was trained on. For a d<k> schedule the
source is pass 1's depth-k rows through the final norm (the dose-response maps). Every image row is
used, the sink (sequence position 0) included, as the extra passes replace every one.

The images and the fit / selection / held-out split are C1's (devtools/two_pass_split_fit.py):
the first 30 training images of each ImageNet-100 class, 24 to fit (2,400) and 6 to choose
the ridge penalty (600), plus the first 10 validation images per class (1,000) as a held-out
set no choice touched, each read with the reference "A photo". The map is the affine ridge
[x, 1] W fitted on the fit rows with the penalty (alpha x mean Gram diagonal, intercept
unpenalized) of {0, 1e-6, ..., 1e-1} that has the lowest error on the selection rows.

Writes <out>/<schedule>.pt (schedule, ridge W) per schedule and <out>/maps.json with each
partition's R^2 of the ridge map and of the raw rows rescaled to the target's RMS (what the
splice does without a map), R^2 = 1 - SSE / sum over channels of the centred sum of squares.

  python devtools/extra_passes_fit.py <checkpoint> <out dir> --schedule e --schedule t [--limit N]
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
from extra_passes import ExtraPasses, valid_schedule
from likelihood_suite import imagenet100_classes, imagenet100_train, imagenet100_val
from PIL import Image
from two_pass_split_fit import ALPHAS, PARTS, Moments, solve

from vlm.inference.eval import (
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
    set_self_distill_eval_path,
)
from vlm.utils import conversation as conversation_lib


def fit_ridge(moments: dict[str, Moments]) -> tuple[torch.Tensor, dict[str, Any]]:
    """The selected ridge map and every partition's R^2 (ridge, and rescaled raw rows)."""
    fit, select = moments["fit"], moments["select"]
    diag = float(torch.diagonal(fit.xx)[:-1].mean())
    by_alpha = []
    for alpha in ALPHAS:
        try:
            by_alpha.append(select.sse_linear(solve(fit.xx, fit.xy, alpha * diag)))
        except RuntimeError:
            by_alpha.append(float("inf"))
    best = min(range(len(ALPHAS)), key=by_alpha.__getitem__)
    ridge = solve(fit.xx, fit.xy, ALPHAS[best] * diag)
    report = {
        "rows": {part: m.n for part, m in moments.items()},
        "ridge_alpha": ALPHAS[best],
        "ridge_selection_r2_by_alpha": {
            str(a): 1.0 - sse / select.sst() for a, sse in zip(ALPHAS, by_alpha, strict=True)
        },
        "r2": {
            part: {
                "rescaled": 1.0 - float(m.b0_sse) / m.sst(),
                "ridge": 1.0 - m.sse_linear(ridge) / m.sst(),
            }
            for part, m in moments.items()
        },
    }
    return ridge.float().cpu(), report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--schedule", action="append", required=True)
    parser.add_argument("--train-per-class", type=int, default=30)
    parser.add_argument("--select-per-class", type=int, default=6)
    parser.add_argument("--val-per-class", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="images per partition (smoke)")
    args = parser.parse_args()
    for schedule in args.schedule:
        if not valid_schedule(schedule):
            raise ValueError(f"schedule {schedule!r} must be a string of e and t steps or d<k>")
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
    moments = {s: {part: Moments(dim, device) for part in PARTS} for s in args.schedule}
    current: list[str] = []
    probes = {
        s: ExtraPasses(
            model,
            s,
            recorder=lambda source, target, s=s: moments[s][current[0]].add(source, target),
        )
        for s in args.schedule
    }
    input_ids, labels, data_args = reference_inputs(model, processor, "A photo")
    start = time.time()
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
            for schedule, probe in probes.items():
                before = moments[schedule][part].n
                probe.install()
                try:
                    run_prepared_backbone(model, batch)
                finally:
                    probe.remove()
                if moments[schedule][part].n == before or probe.readings != index + 1:
                    raise RuntimeError(f"schedule {schedule} did not reach the reading pass")
        if (index + 1) % 200 == 0 or index + 1 == len(work):
            print(f"[fit] {index + 1}/{len(work)} ({time.time() - start:.0f}s)", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "model_info": info,
        "images": {part: sum(1 for _, p in work if p == part) for part in PARTS},
        "reference": "A photo",
        "sink_included": True,
        "target": "pass 1 final-norm image rows",
        "schedules": {},
    }
    for schedule in args.schedule:
        ridge, fitted = fit_ridge(moments[schedule])
        torch.save({"schedule": schedule, "ridge": ridge}, args.out / f"{schedule}.pt")
        report["schedules"][schedule] = fitted
        print(schedule, json.dumps(fitted["r2"]), f"alpha {fitted['ridge_alpha']}", flush=True)
    (args.out / "maps.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
