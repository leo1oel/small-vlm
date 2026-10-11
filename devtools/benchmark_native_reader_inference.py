"""Matched prefill/decode benchmark for native image-reader checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=CHECKPOINT",
        help="model label and checkpoint; repeat for every matched arm",
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measured-runs", type=int, default=5)
    return parser.parse_args()


def parse_models(values: list[str]) -> list[tuple[str, Path]]:
    models: list[tuple[str, Path]] = []
    for value in values:
        name, separator, checkpoint = value.partition("=")
        if not separator or not name.strip() or not checkpoint.strip():
            raise ValueError(f"--model must be NAME=CHECKPOINT, got {value!r}")
        path = Path(checkpoint).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"checkpoint does not exist: {path}")
        models.append((name.strip(), path))
    if len({name for name, _ in models}) != len(models):
        raise ValueError("--model labels must be unique")
    return models


class ModuleCudaTimer:
    """Record one CUDA event pair for every invocation of a module."""

    def __init__(self, module: torch.nn.Module, *, record_query_length: bool = False) -> None:
        self.calls: list[tuple[torch.cuda.Event, torch.cuda.Event, int | None]] = []
        self.record_query_length = record_query_length
        self._pending: list[tuple[torch.cuda.Event, int | None]] = []
        self._pre_handle = module.register_forward_pre_hook(self._pre, with_kwargs=True)
        self._post_handle = module.register_forward_hook(self._post, with_kwargs=True)

    def _pre(
        self,
        _module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        query_length = None
        if self.record_query_length:
            tensor = kwargs.get("inputs_embeds")
            if tensor is None:
                tensor = kwargs.get("input_ids")
            if tensor is None and args and isinstance(args[0], torch.Tensor):
                tensor = args[0]
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
                query_length = int(tensor.shape[1])
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self._pending.append((start, query_length))

    def _post(
        self,
        _module: torch.nn.Module,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        _output: Any,
    ) -> None:
        if not self._pending:
            raise RuntimeError("CUDA timer post-hook ran without a matching pre-hook")
        start, query_length = self._pending.pop()
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.calls.append((start, end, query_length))

    def reset(self) -> None:
        if self._pending:
            raise RuntimeError("cannot reset a CUDA timer with an unfinished call")
        self.calls.clear()

    def measurements(self) -> list[dict[str, float | int | None]]:
        return [
            {"milliseconds": float(start.elapsed_time(end)), "query_length": query_length}
            for start, end, query_length in self.calls
        ]

    def close(self) -> None:
        self._pre_handle.remove()
        self._post_handle.remove()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def aggregate(runs: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = [float(run[key]) for run in runs]
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "p90": percentile(values, 0.9),
    }


def benchmark_model(
    name: str,
    checkpoint: Path,
    image: Image.Image,
    *,
    max_new_tokens: int,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    model, processor, model_info = load_model(str(checkpoint), bf16=True, device="cuda")
    conv_mode = resolve_conv_mode(model.config, pretrained=str(checkpoint))
    if conv_mode != "plain":
        raise ValueError(f"matched reader benchmark expects plain checkpoints, got {conv_mode!r}")
    tower = getattr(model.model, "vision_model", None)
    encoder_timer = ModuleCudaTimer(tower) if tower is not None else None

    model_timer = ModuleCudaTimer(model, record_query_length=True)
    connector_timer = ModuleCudaTimer(model.model.connector)
    backbone_timer = ModuleCudaTimer(model.model, record_query_length=True)
    has_preparation = (
        bool(getattr(model.config, "shared_image_preparation", False))
        or str(getattr(model.config, "source_conditional_precomputed_source", "none")) != "none"
    )
    old_min_new_tokens = model.generation_config.min_new_tokens
    model.generation_config.min_new_tokens = max_new_tokens
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    runs: list[dict[str, Any]] = []
    try:
        for run_index in range(warmup_runs + measured_runs):
            model_timer.reset()
            connector_timer.reset()
            backbone_timer.reset()
            if encoder_timer is not None:
                encoder_timer.reset()
            gc.collect()
            torch.cuda.synchronize()
            baseline_allocated = torch.cuda.memory_allocated()
            baseline_reserved = torch.cuda.memory_reserved()
            torch.cuda.reset_peak_memory_stats()
            overall_start = torch.cuda.Event(enable_timing=True)
            overall_end = torch.cuda.Event(enable_timing=True)
            wall_start = time.perf_counter()
            overall_start.record()
            generated = generate_response(
                model,
                processor,
                "",
                images=image,
                conv_mode=conv_mode,
                temperature=0.0,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                stop_strings=[],
            )
            overall_end.record()
            torch.cuda.synchronize()
            wall_seconds = time.perf_counter() - wall_start
            model_calls = model_timer.measurements()
            connector_calls = connector_timer.measurements()
            backbone_calls = backbone_timer.measurements()
            if len(backbone_calls) != len(model_calls) + int(has_preparation):
                raise RuntimeError(f"unexpected shared-backbone pass count for {name}")
            preparation_ms = float(backbone_calls[0]["milliseconds"]) if has_preparation else 0.0
            encoder_calls = encoder_timer.measurements() if encoder_timer is not None else []
            if len(encoder_calls) != int(encoder_timer is not None):
                raise RuntimeError(f"unexpected encoder call count for {name}")
            encoder_ms = sum(float(call["milliseconds"]) for call in encoder_calls)
            if not model_calls or model_calls[0]["query_length"] in (None, 1):
                raise RuntimeError(
                    f"did not capture a multimodal prefill for {name}: {model_calls}"
                )
            if any(call["query_length"] != 1 for call in model_calls[1:]):
                raise RuntimeError(f"non-unit cached decode call for {name}: {model_calls[1:]}")
            if len(connector_calls) != 1:
                raise RuntimeError(
                    f"expected one raw-patch connector call for {name}, got {len(connector_calls)}"
                )
            connector_ms = float(connector_calls[0]["milliseconds"])
            lm_prefill_ms = float(model_calls[0]["milliseconds"])
            decode_ms = sum(float(call["milliseconds"]) for call in model_calls[1:])
            decode_steps = len(model_calls) - 1
            run = {
                "run_index": run_index - warmup_runs,
                "warmup": run_index < warmup_runs,
                "spliced_prefill_tokens": int(model_calls[0]["query_length"]),
                "generated_forward_steps": len(model_calls),
                "cached_decode_steps": decode_steps,
                "connector_ms": connector_ms,
                "encoder_ms": encoder_ms,
                "image_preparation_ms": preparation_ms,
                "lm_prefill_ms": lm_prefill_ms,
                "prefill_ms": encoder_ms + connector_ms + preparation_ms + lm_prefill_ms,
                "cached_decode_ms": decode_ms,
                "cached_decode_tokens_per_second": decode_steps / (decode_ms / 1000.0),
                "overall_cuda_ms": float(overall_start.elapsed_time(overall_end)),
                "wall_seconds": wall_seconds,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "incremental_peak_allocated_bytes": max(
                    0, torch.cuda.max_memory_allocated() - baseline_allocated
                ),
                "incremental_peak_reserved_bytes": max(
                    0, torch.cuda.max_memory_reserved() - baseline_reserved
                ),
                "generated_text_preview": generated[:200],
            }
            print(
                f"{name} run={run['run_index']} warmup={run['warmup']} "
                f"prefill={run['prefill_ms']:.3f}ms "
                f"decode={run['cached_decode_tokens_per_second']:.2f} tok/s "
                f"peak={run['peak_allocated_bytes'] / 2**30:.3f} GiB",
                flush=True,
            )
            if not run["warmup"]:
                runs.append(run)
    finally:
        model.generation_config.min_new_tokens = old_min_new_tokens
        model_timer.close()
        connector_timer.close()
        backbone_timer.close()
        if encoder_timer is not None:
            encoder_timer.close()
        del model, processor, tower
        gc.collect()
        torch.cuda.empty_cache()

    scalar_keys = (
        "connector_ms",
        "encoder_ms",
        "image_preparation_ms",
        "lm_prefill_ms",
        "prefill_ms",
        "cached_decode_ms",
        "cached_decode_tokens_per_second",
        "overall_cuda_ms",
        "wall_seconds",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "incremental_peak_allocated_bytes",
        "incremental_peak_reserved_bytes",
    )
    return {
        "name": name,
        "checkpoint": str(checkpoint),
        "parameter_count": parameter_count,
        "model_info": model_info,
        "conversation_mode": conv_mode,
        "runs": runs,
        "summary": {key: aggregate(runs, key) for key in scalar_keys},
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires CUDA")
    if args.max_new_tokens < 2 or args.warmup_runs < 0 or args.measured_runs < 1:
        raise ValueError("need max-new-tokens >= 2, warmup-runs >= 0, measured-runs >= 1")
    models = parse_models(args.model)
    if not args.image.is_file():
        raise FileNotFoundError(args.image)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    result = {
        "protocol": {
            "purpose": "matched native-reader inference efficiency diagnostic",
            "device": torch.cuda.get_device_name(),
            "image": str(args.image.resolve()),
            "image_size": list(image.size),
            "batch_size": 1,
            "query": "",
            "conversation_mode": "plain",
            "decoding": "greedy, forced to exactly max_new_tokens",
            "max_new_tokens": args.max_new_tokens,
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.measured_runs,
            "timing": (
                "CUDA events; prefill = optional encoder + connector + optional shared image preparation "
                "+ first cached LM forward; "
                "cached decode counts the remaining unit-query LM forwards"
            ),
            "memory": (
                "torch CUDA peak allocated/reserved after reset immediately before each "
                "generation; incremental peak is relative to loaded-model baseline"
            ),
        },
        "models": [],
    }
    for name, checkpoint in models:
        result["models"].append(
            benchmark_model(
                name,
                checkpoint,
                image,
                max_new_tokens=args.max_new_tokens,
                warmup_runs=args.warmup_runs,
                measured_runs=args.measured_runs,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
