"""Fit conditioned message adapters from a previously captured activation cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from caption_message_conditioned_reachability import (
    evaluate,
    fit_adapter,
    mean_layer_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--architecture",
        choices=("post_mix", "token_cross_attention"),
        required=True,
    )
    parser.add_argument("--ranks", type=int, nargs="+", required=True)
    parser.add_argument("--fit-samples", type=int, default=48)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-images", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--null-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def split_arguments(
    tensors: dict[str, torch.Tensor],
    architecture: str,
    fit_samples: int,
    fit: bool,
) -> list[torch.Tensor]:
    rows = slice(None, fit_samples) if fit else slice(fit_samples, None)
    prefix = "image_states" if architecture == "token_cross_attention" else "input"
    arguments = [
        tensors[key][rows].to("cuda")
        for key in (
            "query_real",
            "query_gray",
            f"{prefix}_real",
            f"{prefix}_gray",
            "student_delta",
            "target",
        )
    ]
    if architecture == "token_cross_attention":
        arguments.append(tensors["image_mask"][rows].to("cuda"))
    return arguments


def main() -> None:
    args = parse_args()
    if not args.activation_cache.is_file():
        raise FileNotFoundError(args.activation_cache)
    tensors: dict[str, torch.Tensor] = torch.load(
        args.activation_cache, map_location="cpu", weights_only=True
    )
    sample_count = tensors["target"].shape[0]
    if not 3 <= args.fit_samples < sample_count:
        raise ValueError("fit-samples must leave at least one held-out image")
    methods: dict[str, Any] = {}
    for rank in sorted(set(args.ranks)):
        adapter, history = fit_adapter(rank, tensors, args)
        methods[f"rank_{rank}"] = {
            "parameter_count": sum(parameter.numel() for parameter in adapter.parameters()),
            "history": history,
            "fit": evaluate(
                adapter,
                *split_arguments(tensors, args.architecture, args.fit_samples, fit=True),
            ),
            "held_out": evaluate(
                adapter,
                *split_arguments(tensors, args.architecture, args.fit_samples, fit=False),
            ),
        }
        del adapter
        torch.cuda.empty_cache()
    result = {
        "activation_cache": str(args.activation_cache.resolve()),
        "architecture": args.architecture,
        "num_samples": sample_count,
        "fit_samples": args.fit_samples,
        "held_out_samples": sample_count - args.fit_samples,
        "null_weight": args.null_weight,
        "baseline": {
            "fit": mean_layer_metrics(
                tensors["student_delta"][: args.fit_samples],
                tensors["target"][: args.fit_samples],
            ),
            "held_out": mean_layer_metrics(
                tensors["student_delta"][args.fit_samples :],
                tensors["target"][args.fit_samples :],
            ),
        },
        "methods": methods,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    print(f"output={args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
