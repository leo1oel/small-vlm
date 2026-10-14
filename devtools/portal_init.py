"""Compute PORTAL closed-form initial weights (PT1, PT2, PT6) for a campaign arm.

It runs the arm's normal training entry (the same config, overrides, model build and
energon data stream as its run) but replaces train() with a statistics pass over the
first --images training images, one sample per microbatch so no padding enters the
moments, then writes the new tensors as a ``model.init_state`` safetensors file
(merged over --base-init-state when given, e.g. an N2 cross-wired model). The model
math is vlm.models.portal; targets:

  connector  PT1: an external arm's mlp_2_gelu connector, tower outputs -> the
             language model's input-embedding table (rows of real tokens), W2 = I.
  kv         PT2: every layer's visual K and V projections, per KV head, so image
             rows' keys and values take the text rows' second moments. Layers are fitted
             in order, each pass seeing the earlier layers already mapped.
  stem-kv    PT2 for N-none: first the native patch stem (raw patches -> input
             embeddings), then kv.
  reader-o   PT6: every layer's conditional-reader output projection, image messages
             at text rows -> the native attention update at those rows, in order.

  devtools/campaign.py portal <arm> --size 0.6b --target connector --out <file>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from vlm.models.portal import (
    Moments,
    apply_to_projection,
    connector_state,
    per_head_maps,
    portal_map,
)


class StopForward(Exception):
    """Raised by a hook once the layers a pass needs have run."""


def to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(item, device) for item in value)
    return value


CURRENT: dict[str, Any] = {}


def first_samples(loader: Any, images: int) -> list[dict[str, Any]]:
    """The first `images` single-sample model inputs of the stream, kept on the CPU so
    every pass (one per layer when fitting in order) sees the same images."""
    samples = []
    for batch in loader:
        batch = dict(batch)
        batch.pop("labels", None)
        samples.append(batch)
        if len(samples) >= images:
            break
    return samples


def run_pass(model: Any, samples: list[dict[str, Any]], device: torch.device) -> int:
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for sample in samples:
            inputs = to_device(sample, device)
            CURRENT["pixel_attention_mask"] = inputs.get("pixel_attention_mask")
            try:
                model(**inputs, use_cache=False)
            except StopForward:
                pass
    return len(samples)


def visual_mask(module: Any) -> torch.Tensor:
    mask = getattr(module, "_visual_mask", None)
    if mask is None:
        raise RuntimeError("no image mask on a routed projection: is this a native ARM-E arm?")
    return mask[..., 0].bool()


def embedding_moments(model: Any, processor: Any) -> Moments:
    table = model.get_input_embeddings().weight.detach()
    rows = table[: len(processor.tokenizer)].float()
    moments = Moments(rows.shape[1], device=rows.device)
    moments.add(rows)
    return moments


def fit_connector(model, samples, processor, args, device) -> dict[str, torch.Tensor]:
    connector = model.model.connector
    source = None

    def capture(_module, inputs):
        nonlocal source
        features = inputs[0]
        mask = CURRENT.get("pixel_attention_mask")
        if isinstance(mask, (list, tuple)):
            mask = torch.stack(list(mask))  # one row per image, as encode_images packs them
        if mask is not None and mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask is not None and tuple(mask.shape) == tuple(features.shape[:2]):
            rows = features[mask.bool()].float()  # drop NaFlex right-padding rows
        else:
            rows = features.reshape(-1, features.shape[-1]).float()
        if source is None:
            source = Moments(rows.shape[1], device=device)
        source.add(rows)
        raise StopForward

    handle = connector.register_forward_pre_hook(capture)
    try:
        run_pass(model, samples, device)
    finally:
        handle.remove()
    weight, bias = portal_map(
        source,
        embedding_moments(model, processor),
        args.rank,
        centered=True,
        min_scale=args.min_scale,
    )
    prefix = next(
        name for name, _ in model.named_modules() if name.endswith("connector.projection_layer")
    )
    print(
        f"connector: {source.count} tower rows -> {weight.shape[0]}-d embeddings, rank {min(args.rank, *weight.shape)}"
    )
    return connector_state(prefix, weight, bias)


def fit_stem(model, samples, processor, args, device) -> dict[str, torch.Tensor]:
    stem = model.model.connector.projection_layer
    source = Moments(stem.in_features, device=device)

    def capture(_module, inputs):
        source.add(inputs[0].float())
        raise StopForward

    handle = stem.register_forward_pre_hook(capture)
    try:
        run_pass(model, samples, device)
    finally:
        handle.remove()
    weight, bias = portal_map(
        source,
        embedding_moments(model, processor),
        args.rank,
        centered=True,
        min_scale=args.min_scale,
    )
    with torch.no_grad():
        stem.weight.data = weight.to(device, torch.float32)
        stem.bias.data = bias.to(device, torch.float32)
    prefix = next(name for name, module in model.named_modules() if module is stem)
    print(f"stem: {source.count} raw patches -> embedding statistics")
    return {
        f"{prefix}.weight": stem.weight.detach().float().cpu(),
        f"{prefix}.bias": stem.bias.detach().float().cpu(),
    }


def fit_kv(model, samples, args, device) -> dict[str, torch.Tensor]:
    layers = model.model.layers
    heads = int(
        model.config.text_config.num_key_value_heads
        if hasattr(model.config, "text_config")
        else model.config.num_key_value_heads
    )
    out: dict[str, torch.Tensor] = {}
    names = {module: name for name, module in model.named_modules()}
    for index, layer in enumerate(layers):
        attention = layer.self_attn
        stats: dict[str, tuple[list[Moments], list[Moments]]] = {}

        def make_hook(kind: str):
            def hook(module, inputs, output):
                mask = visual_mask(module)
                hidden = inputs[0]
                visual = module.proj_visual(hidden)[mask].float()
                text = output[~mask].float()
                head_dim = visual.shape[-1] // heads
                image_heads, text_heads = stats.setdefault(
                    kind,
                    (
                        [Moments(head_dim, device) for _ in range(heads)],
                        [Moments(head_dim, device) for _ in range(heads)],
                    ),
                )
                for head in range(heads):
                    columns = slice(head * head_dim, (head + 1) * head_dim)
                    image_heads[head].add(visual[:, columns])
                    text_heads[head].add(text[:, columns])
                if kind == "v":
                    raise StopForward

            return hook

        handles = [
            attention.k_proj.register_forward_hook(make_hook("k")),
            attention.v_proj.register_forward_hook(make_hook("v")),
        ]
        try:
            run_pass(model, samples, device)
        finally:
            for handle in handles:
                handle.remove()
        for kind, projection in (("k", attention.k_proj), ("v", attention.v_proj)):
            image_heads, text_heads = stats[kind]
            head_map = per_head_maps(image_heads, text_heads, args.kv_rank, args.min_scale).to(
                device
            )
            weight = apply_to_projection(projection.proj_visual.weight, head_map)
            projection.proj_visual.weight.data = weight.to(device)
            out[f"{names[projection.proj_visual]}.weight"] = weight.cpu()
        print(
            f"layer {index}: K/V maps from {image_heads[0].count} image and {text_heads[0].count} text rows",
            flush=True,
        )
    return out


def fit_reader_o(model, samples, args, device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    names = {module: name for name, module in model.named_modules()}
    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        reader = getattr(attention, "conditional_image_o_proj", None)
        if reader is None:
            continue
        source = Moments(reader.in_features, device)
        target = Moments(reader.out_features, device)

        def read_source(module, inputs):
            rows = inputs[0]
            text = ~visual_mask(attention.o_proj)
            source.add(rows[text].float())

        def read_target(module, inputs, output):
            if output.shape[-1] != reader.out_features:
                return
            text = ~visual_mask(module)
            target.add(output[text].float())
            # The native update is formed before the reader's; stop after both.

        def stop(module, inputs, output):
            raise StopForward

        handles = [
            reader.register_forward_pre_hook(read_source),
            attention.o_proj.register_forward_hook(read_target),
            reader.register_forward_hook(stop),
        ]
        try:
            run_pass(model, samples, device)
        finally:
            for handle in handles:
                handle.remove()
        weight, _ = portal_map(source, target, args.rank, centered=False, min_scale=args.min_scale)
        reader.weight.data = weight.to(device, torch.float32)
        out[f"{names[reader]}.weight"] = reader.weight.detach().float().cpu()
        print(f"layer {index}: reader O from {source.count} text rows", flush=True)
    if not out:
        raise RuntimeError("no conditional_image_o_proj: reader-o needs a conditional-reader arm")
    return out


def collect(
    model,
    training_args,
    data_module,
    processor,
    energon_loader=None,
    energon_num_workers=0,
    *,
    args,
):
    del data_module, energon_num_workers
    if energon_loader is None:
        raise RuntimeError("PORTAL statistics read the energon training stream")
    device = training_args.device
    model.eval()
    started = time.time()
    samples = first_samples(energon_loader, args.images)
    print(f"PORTAL statistics over {len(samples)} single-sample batches", flush=True)
    if args.target == "connector":
        state = fit_connector(model, samples, processor, args, device)
    elif args.target == "kv":
        state = fit_kv(model, samples, args, device)
    elif args.target == "stem-kv":
        state = fit_stem(model, samples, processor, args, device)
        state |= fit_kv(model, samples, args, device)
    else:
        state = fit_reader_o(model, samples, args, device)
    merged = load_file(args.base_init_state) if args.base_init_state else {}
    merged.update({name: tensor.contiguous() for name, tensor in state.items()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out))
    record = {
        "target": args.target,
        "images": args.images,
        "rank": args.rank,
        "kv_rank": args.kv_rank,
        "min_scale": args.min_scale,
        "base_init_state": args.base_init_state,
        "tensors": sorted(state),
        "seconds": round(time.time() - started, 1),
    }
    out.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {len(state)} PORTAL tensors ({len(merged)} in all) to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--target", required=True, choices=("connector", "kv", "stem-kv", "reader-o")
    )
    parser.add_argument("--images", type=int, default=1024)
    parser.add_argument(
        "--rank", type=int, default=512, help="k of the connector, stem and reader maps"
    )
    parser.add_argument("--kv-rank", type=int, default=128, help="k of each KV head's map")
    parser.add_argument("--min-scale", type=float, default=1e-3)
    parser.add_argument("--base-init-state", help="merge the new tensors over this init_state")
    parser.add_argument("--out", required=True)
    args, hydra_argv = parser.parse_known_args()
    sys.argv = [sys.argv[0], *hydra_argv]
    from run_vlm_with_sdpa_backend import configure_sdpa_backends

    configure_sdpa_backends()
    import vlm.vlm as entry

    entry.train = lambda *a, **k: collect(*a, **k, args=args)
    entry.main_cli()


if __name__ == "__main__":
    main()
