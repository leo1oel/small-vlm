"""Check whether conditional-image augmented values retain fused SDPA kernels."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    return parser.parse_args()


def one_case(
    *,
    query_length: int,
    key_length: int,
    value_dim: int,
    backend: SDPBackend | None,
    warmup: int,
    repeats: int,
) -> dict[str, object]:
    query = torch.randn(1, 16, query_length, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 16, key_length, 64, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(1, 16, key_length, value_dim, device="cuda", dtype=torch.bfloat16)
    context = nullcontext() if backend is None else sdpa_kernel(backend)
    try:
        with context:
            for _ in range(warmup):
                torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, is_causal=query_length > 1
                )
            torch.cuda.synchronize()
            elapsed = []
            for _ in range(repeats):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                output = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, is_causal=query_length > 1
                )
                end.record()
                torch.cuda.synchronize()
                elapsed.append(float(start.elapsed_time(end)))
        return {
            "success": True,
            "median_ms": statistics.median(elapsed),
            "mean_ms": statistics.fmean(elapsed),
            "output_shape": list(output.shape),
        }
    except Exception as error:
        torch.cuda.synchronize()
        return {"success": False, "error": f"{type(error).__name__}: {error}"}


def main() -> None:
    args = parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    backends: list[tuple[str, SDPBackend | None]] = [
        ("automatic", None),
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]
    cases = {}
    wall_start = time.perf_counter()
    for phase, query_length, key_length in (
        ("prefill", 512, 512),
        ("decode", 1, 512),
    ):
        for value_dim in (64, 129, 136):
            for backend_name, backend in backends:
                name = f"{phase}-v{value_dim}-{backend_name}"
                cases[name] = one_case(
                    query_length=query_length,
                    key_length=key_length,
                    value_dim=value_dim,
                    backend=backend,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                print(name, cases[name], flush=True)
    payload = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cudnn_sdpa": torch.backends.cuda.cudnn_sdp_enabled(),
        "protocol": {
            "batch": 1,
            "heads": 16,
            "qk_dim": 64,
            "normal_value_dim": 64,
            "semantic_augmented_value_dim": 129,
            "aligned_augmented_value_dim": 136,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "cases": cases,
        "wall_seconds": time.perf_counter() - wall_start,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
