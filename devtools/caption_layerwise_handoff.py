"""Localize image-to-text handoff through the native ARM-C depth.

For one fixed caption target, run the checkpoint with its correct image and with
a cyclically shuffled image resized to the correct image's pixel geometry. At
every decoder-layer boundary, patch only the correct image rows or only the
correct text rows into the shuffled trajectory, then execute the unchanged
suffix of the model. Geometry matching is required for a valid residual swap in
NaFlex models; the shuffled pixels still come from a different image.

The two interventions answer different causal questions:

* image rows: how much correct visual evidence remains readable after depth d;
* text rows: how much correct-image evidence has already entered text by depth d.

An all-row patch is an exact replay control at every depth. No parameter, loss,
mask, position, or model input outside the selected residual rows is changed.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from caption_cross_model_intervention import Snapshot, prepare_batch, run_backbone
from PIL import Image
from torch import Tensor, nn

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    return parser.parse_args()


def replace_rows(recipient: Tensor, donor: Tensor, row_mask: Tensor) -> Tensor:
    if recipient.shape != donor.shape or row_mask.shape != recipient.shape[:2]:
        raise ValueError(
            "handoff geometry mismatch: "
            f"recipient={tuple(recipient.shape)}, donor={tuple(donor.shape)}, "
            f"mask={tuple(row_mask.shape)}"
        )
    return torch.where(
        row_mask[..., None],
        donor.to(device=recipient.device, dtype=recipient.dtype),
        recipient,
    )


class BoundaryPatch:
    """Replace selected residual rows at one decoder-layer input."""

    def __init__(self, layer: nn.Module, donor: Tensor, row_mask: Tensor) -> None:
        self.handle = layer.register_forward_pre_hook(
            self._hook(donor, row_mask),
            with_kwargs=True,
        )

    @staticmethod
    def _hook(donor: Tensor, row_mask: Tensor):
        def hook(
            _module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("handoff hook received no decoder hidden state")
            patched = replace_rows(hidden, donor, row_mask)
            if "hidden_states" in kwargs:
                return args, {**kwargs, "hidden_states": patched}
            return (patched, *args[1:]), kwargs

        return hook

    def close(self) -> None:
        self.handle.remove()


def run_patch(
    model: Any,
    shuffled_batch: Any,
    correct: Snapshot,
    shuffled: Snapshot,
    *,
    depth: int,
    row_mask: Tensor,
) -> Snapshot:
    num_layers = len(model.model.layers)
    if correct.final_hidden is None or shuffled.final_hidden is None:
        raise ValueError("handoff patch requires captured final hidden states")
    if depth == num_layers:
        return Snapshot(
            final_hidden=replace_rows(shuffled.final_hidden, correct.final_hidden, row_mask)
        )
    if depth < 0 or depth >= num_layers or depth not in correct.hidden:
        raise ValueError(f"invalid handoff depth {depth}")
    patch = BoundaryPatch(model.model.layers[depth], correct.hidden[depth], row_mask)
    try:
        return run_backbone(model, shuffled_batch)
    finally:
        patch.close()


def nll_metrics(model: Any, snapshot: Snapshot, batch: Any) -> dict[str, Any]:
    if snapshot.final_hidden is None or batch.labels is None:
        raise ValueError("handoff NLL requires final hidden states and labels")
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    shifted = F.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted[0].ne(ignore_index) & batch.valid_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    targets = shifted[0, positions]
    with torch.inference_mode():
        logits = model.lm_head(snapshot.final_hidden[0, positions]).float()
        nll = F.cross_entropy(logits, targets, reduction="none")
    text_queries = ~batch.image_mask[0, positions]
    first_eight = torch.arange(nll.numel(), device=nll.device) < 8
    first_eight_text = first_eight & text_queries

    def selected_mean(mask: Tensor) -> float:
        return float(nll[mask].mean()) if bool(mask.any()) else float("nan")

    return {
        "all": float(nll.mean()),
        "first_1": float(nll[0]),
        "first_8": float(nll[: min(8, nll.numel())].mean()),
        "first_8_text_queries": selected_mean(first_eight_text),
        "text_queries": selected_mean(text_queries),
        "target_tokens": int(nll.numel()),
    }


def validate_geometry(correct_batch: Any, shuffled_batch: Any) -> None:
    for name in ("attention_mask", "labels", "image_block_ids"):
        correct = getattr(correct_batch, name)
        shuffled = getattr(shuffled_batch, name)
        if correct is None or shuffled is None or not torch.equal(correct, shuffled):
            raise ValueError(f"correct/shuffled {name} differs")
    correct_positions = correct_batch.image_position_ids
    shuffled_positions = shuffled_batch.image_position_ids
    if (correct_positions is None) != (shuffled_positions is None):
        raise ValueError("only one correct/shuffled run has image position IDs")
    if correct_positions is not None and shuffled_positions is not None:
        if len(correct_positions) != len(shuffled_positions) or any(
            not torch.equal(left, right)
            for left, right in zip(correct_positions, shuffled_positions, strict=True)
        ):
            raise ValueError("correct/shuffled image positions differ")
    text_mask = ~correct_batch.image_mask
    if not torch.equal(
        correct_batch.inputs_embeds[text_mask],
        shuffled_batch.inputs_embeds[text_mask],
    ):
        raise ValueError("correct/shuffled text inputs differ before the first layer")


def bootstrap(values: list[float], *, seed: int) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = array[rng.integers(0, len(array), size=(20_000, len(array)))].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "positive_fraction": float((array > 0).mean()),
    }


def summarize(rows: list[dict[str, Any]], num_layers: int) -> dict[str, Any]:
    by_key = {(row["key"], row["variant"], row["depth"]): row for row in rows}
    keys = sorted({row["key"] for row in rows})
    metrics = ("all", "first_8", "first_8_text_queries", "text_queries")
    result: dict[str, Any] = {}
    for variant_index, variant in enumerate(("image_rows", "text_rows")):
        result[variant] = []
        for depth in range(num_layers + 1):
            record: dict[str, Any] = {"depth": depth}
            for metric_index, metric in enumerate(metrics):
                recovery = [
                    by_key[(key, "shuffled", -1)]["nll"][metric]
                    - by_key[(key, variant, depth)]["nll"][metric]
                    for key in keys
                ]
                record[metric] = bootstrap(
                    recovery,
                    seed=20260821 + 1000 * variant_index + 10 * depth + metric_index,
                )
            result[variant].append(record)
    baseline_gap = {}
    for metric_index, metric in enumerate(metrics):
        values = [
            by_key[(key, "shuffled", -1)]["nll"][metric]
            - by_key[(key, "correct", -1)]["nll"][metric]
            for key in keys
        ]
        baseline_gap[metric] = bootstrap(values, seed=20270821 + metric_index)
    result["shuffled_minus_correct"] = baseline_gap
    return result


def main() -> None:
    args = parse_args()
    if args.max_samples < 2 or args.max_target_tokens < 8:
        raise ValueError("handoff diagnostic needs at least two samples and eight targets")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as source:
            images.append(source.convert("RGB"))

    rows: list[dict[str, Any]] = []
    all_row_replay_max_error = 0.0
    depth_zero_image_replay_max_error = 0.0
    num_layers = len(model.model.layers)
    try:
        for sample_index, sample in enumerate(samples):
            batches = []
            snapshots = []
            correct_image = images[sample_index]
            shuffled_image = images[(sample_index + 1) % len(images)].resize(
                correct_image.size,
                Image.Resampling.BICUBIC,
            )
            for image in (correct_image, shuffled_image):
                batch, _, _ = prepare_batch(
                    model,
                    processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                batches.append(batch)
                snapshots.append(run_backbone(model, batch, capture=True))
            correct_batch, shuffled_batch = batches
            correct, shuffled = snapshots
            validate_geometry(correct_batch, shuffled_batch)
            for variant, snapshot in (("correct", correct), ("shuffled", shuffled)):
                rows.append(
                    {
                        "key": sample["key"],
                        "variant": variant,
                        "depth": -1,
                        "nll": nll_metrics(model, snapshot, shuffled_batch),
                    }
                )

            image_mask = shuffled_batch.image_mask
            text_mask = ~image_mask
            all_mask = torch.ones_like(image_mask)
            for depth in range(num_layers + 1):
                patched = {}
                for variant, row_mask in (
                    ("image_rows", image_mask),
                    ("text_rows", text_mask),
                    ("all_rows_replay", all_mask),
                ):
                    snapshot = run_patch(
                        model,
                        shuffled_batch,
                        correct,
                        shuffled,
                        depth=depth,
                        row_mask=row_mask,
                    )
                    patched[variant] = snapshot
                    rows.append(
                        {
                            "key": sample["key"],
                            "variant": variant,
                            "depth": depth,
                            "nll": nll_metrics(model, snapshot, shuffled_batch),
                        }
                    )
                if correct.final_hidden is None:
                    raise RuntimeError("correct run has no final hidden state")
                replay_error = float(
                    (patched["all_rows_replay"].final_hidden - correct.final_hidden)
                    .abs()
                    .max()
                )
                all_row_replay_max_error = max(all_row_replay_max_error, replay_error)
                if depth == 0:
                    image_error = float(
                        (patched["image_rows"].final_hidden - correct.final_hidden)
                        .abs()
                        .max()
                    )
                    depth_zero_image_replay_max_error = max(
                        depth_zero_image_replay_max_error,
                        image_error,
                    )
            print(
                f"[{sample_index + 1:02d}/{len(samples)}] {sample['key']} "
                f"depths={num_layers + 1}",
                flush=True,
            )
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    result = {
        "experiment": "native_armc_layerwise_image_text_handoff",
        "checkpoint": str(args.checkpoint.resolve()),
        "model_info": model_info,
        "num_samples": len(samples),
        "max_target_tokens": args.max_target_tokens,
        "protocol": {
            "donor": "correct-image residual rows",
            "recipient": (
                "cyclic-shuffled-image trajectory with the same caption target; "
                "wrong image resized to the correct image pixel dimensions"
            ),
            "boundaries": f"decoder inputs 0..{num_layers - 1} plus final normalized output",
            "image_rows": "remaining correct visual evidence readable by the suffix",
            "text_rows": "correct-image evidence already transferred into text",
            "all_rows_replay": "exact suffix-replay control",
            "uncertainty": "paired image bootstrap, 20000 resamples",
        },
        "all_row_replay_max_final_hidden_error": all_row_replay_max_error,
        "depth_zero_image_replay_max_final_hidden_error": depth_zero_image_replay_max_error,
        "replay_exact": all_row_replay_max_error == 0.0
        and depth_zero_image_replay_max_error == 0.0,
        "summary": summarize(rows, num_layers),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"output={args.output}", flush=True)
    if not result["replay_exact"]:
        raise RuntimeError(
            "handoff replay is not exact: "
            f"all_rows={all_row_replay_max_error}, depth0_image={depth_zero_image_replay_max_error}"
        )


if __name__ == "__main__":
    main()
