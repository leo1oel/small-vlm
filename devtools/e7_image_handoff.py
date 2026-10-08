"""E7: same-prompt decoder image-read and handoff probes.

This deliberately narrow implementation supports two public modular Transformers
families (LLaVA-1.5 and Qwen2.5-VL) and four public-native families. It records image attention share, reconstructs the
image-only message *after* ``o_proj``, checks image+non-image against the actual
o_proj output, and fits layerwise image-message / incoming-text-state probes.

The protocol is ImageNet, 100 classes x 20 deterministic images (first 15 fit,
last 5 held out), with the literal prompt ``A photo of``.  Outputs are new E7
artifacts and must not be mixed with fusion-window prefix/suffix interventions.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

PROMPT = "A photo of"


def select_imagenet_100x20(root: Path) -> list[tuple[Path, int, str]]:
    """Deterministically select 20 validation images from each first 100 synsets."""
    val = root / "val"
    by_class: dict[str, list[Path]] = {}
    if val.is_dir():
        by_class = {
            directory.name: sorted(p for p in directory.iterdir() if p.is_file())
            for directory in val.iterdir()
            if directory.is_dir()
        }
    else:
        val = root / "ILSVRC/Data/CLS-LOC/val"
        with (root / "LOC_val_solution.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                synset = row["PredictionString"].split()[0]
                path = val / f"{row['ImageId'].removesuffix('.JPEG')}.JPEG"
                by_class.setdefault(synset, []).append(path)
    classes = sorted(by_class)[:100]
    if len(classes) != 100:
        raise RuntimeError(f"expected >=100 ImageNet val classes under {root}, got {len(classes)}")
    rows = []
    for label, synset in enumerate(classes):
        images = sorted(by_class[synset])[:20]
        if len(images) != 20:
            raise RuntimeError(f"{synset}: expected >=20 images, got {len(images)}")
        for path in images:
            if not path.is_file():
                raise FileNotFoundError(path)
        rows.extend(
            (path, label, "fit" if index < 15 else "heldout") for index, path in enumerate(images)
        )
    return rows


def repeat_kv(values: torch.Tensor, query_heads: int) -> torch.Tensor:
    """Expand (B,K,Hkv,D) values for grouped-query attention."""
    kv_heads = values.shape[2]
    if query_heads % kv_heads:
        raise ValueError(f"query heads {query_heads} not divisible by KV heads {kv_heads}")
    return values.repeat_interleave(query_heads // kv_heads, dim=2)


def reconstruct_post_o(
    attention: torch.Tensor,
    values: torch.Tensor,
    image_keys: torch.Tensor,
    o_proj: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return image, non-image and total post-O messages (B,Q,H).

    ``attention`` is already post-RoPE/post-mask softmax (B,heads,Q,K), so no
    second RoPE implementation is guessed. ``values`` is captured directly from
    v_proj (B,K,KV-heads,head_dim), then expanded according to GQA.
    """
    # Source splitting adds cancellation/rounding absent from the fused kernel.
    # Reconstruct in FP32 rather than rounding each source independently in BF16.
    attention = attention.float()
    expanded = repeat_kv(values.float(), attention.shape[1]).transpose(1, 2)
    mask = image_keys[:, None, None, :].to(attention.dtype)
    image_pre = torch.matmul(attention * mask, expanded)
    other_pre = torch.matmul(attention * (1 - mask), expanded)
    flatten = lambda value: value.transpose(1, 2).contiguous().flatten(2)  # noqa: E731
    # Linear bias belongs to the total message, not either source component.
    image = torch.nn.functional.linear(flatten(image_pre), o_proj.weight.float(), None)
    other = torch.nn.functional.linear(flatten(other_pre), o_proj.weight.float(), None)
    total = image + other
    if o_proj.bias is not None:
        total = total + o_proj.bias
    return image, other, total


def closure_error(reconstructed: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    delta = (reconstructed.float() - actual.float()).abs()
    scale = actual.float().abs().amax().clamp_min(1e-8)
    relative_mae = delta.mean() / actual.float().abs().mean().clamp_min(1e-8)
    return {
        "max_abs": float(delta.amax()),
        "max_relative": float(delta.amax() / scale),
        "relative_mae": float(relative_mae),
    }


def routed_post_o(attention, values, image_keys, text_o, visual_o, visual_queries):
    """EVEv2 source decomposition with its native query-routed O experts.

    EVE routes O by the *query* modality, not key modality.  Projecting every
    source through text O (the tempting shortcut) is therefore incorrect for
    visual queries.
    """
    attention = attention.float()
    expanded = repeat_kv(values.float(), attention.shape[1]).transpose(1, 2)
    key_mask = image_keys[:, None, None, :].to(attention.dtype)
    image_pre = (attention * key_mask) @ expanded
    other_pre = (attention * (1 - key_mask)) @ expanded
    flatten = lambda x: x.transpose(1, 2).contiguous().flatten(2)  # noqa: E731

    def project(x):
        text = torch.nn.functional.linear(flatten(x), text_o.weight.float())
        visual = torch.nn.functional.linear(flatten(x), visual_o.weight.float())
        return torch.where(visual_queries[..., None], visual, text)

    image, other = project(image_pre), project(other_pre)
    text_bias = text_o.bias if text_o.bias is not None else torch.zeros_like(image)
    visual_bias = visual_o.bias if visual_o.bias is not None else torch.zeros_like(image)
    total = image + other + torch.where(visual_queries[..., None], visual_bias, text_bias)
    return image, other, total


def internlm_values(attention, normalized):
    """Extract native InternLM2 V from its fused QKV projection."""
    projected = attention.wqkv(normalized)
    groups = 2 + attention.num_key_value_groups
    shaped = projected.view(
        *normalized.shape[:2], attention.num_key_value_heads, groups, attention.head_dim
    )
    return shaped[..., -1, :]


def prepare_native(adapter, images, tag):
    """Use the established extractor's exact pixel, prompt, and splice routes."""
    impl, model, device = adapter.impl, adapter.model, adapter.device
    if tag == "gemma12":
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ]
            for image in images
        ]
        encoded = impl.processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        encoded = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in encoded.items()
        }
        return model.model, encoded, encoded["input_ids"].eq(impl.image_token_id)
    if tag == "fuyu":
        encoded = impl.processor(
            images=images, text=[PROMPT] * len(images), padding=True, return_tensors="pt"
        )
        patches = encoded.pop("image_patches")
        if isinstance(patches, list):
            patches = torch.cat(patches, dim=0)
        encoded = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in encoded.items()
        }
        encoded["image_patches"] = patches.to(
            device, dtype=model.model.vision_embed_tokens.weight.dtype
        )
        image_mask = encoded["input_ids"].eq(model.config.image_token_id)
        if not torch.all(image_mask.sum(1) == patches.shape[1]):
            raise RuntimeError("Fuyu placeholder/patch count mismatch")
        return model.model, encoded, image_mask
    if tag.startswith("neo") or tag == "mono":
        size = 256 if tag.startswith("neo") else 448
        pixels = adapter.base_module.image_net_tensor(images, size).to(device, dtype=torch.bfloat16)
        encoded = impl.tokenizer([impl.query] * len(images), padding=True, return_tensors="pt").to(
            device
        )
        image_mask = encoded.input_ids.eq(model.img_context_token_id)
        if tag.startswith("neo"):
            from transformers.cache_utils import DynamicCache

            patches = (
                pixels.reshape(len(images), 3, 16, 16, 16, 16)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(-1, 768)
            )
            grid = torch.tensor([[16, 16]] * len(images), device=device)
            visual = model.extract_feature(patches, grid_hw=grid).reshape(len(images), 64, -1)
            indexes = model.get_thw_indexes(encoded.input_ids[0], grid[:1])
            extra = {
                "indexes": indexes,
                "position_ids": torch.arange(encoded.input_ids.shape[1], device=device)[None],
                "cache_position": torch.arange(encoded.input_ids.shape[1], device=device),
                "past_key_values": DynamicCache(config=model.language_model.config),
                "attention_mask": impl._mask(indexes).to(pixels.dtype),
            }
        else:
            visual = model.extract_feature(pixels)
            extra = {
                "attention_mask": encoded.attention_mask,
                "visual_token_mask": image_mask[..., None].to(pixels.dtype),
            }
        state = model.language_model.get_input_embeddings()(encoded.input_ids).clone()
        state[image_mask] = visual.reshape(-1, visual.shape[-1]).to(state.dtype)
        return (
            model.language_model.model,
            {"inputs_embeds": state, **extra},
            image_mask,
        )
    if tag == "eve2":
        input_ids, attention_mask, pixels = impl._inputs(images)
        prepared = model.prepare_inputs_labels_for_multimodal(
            input_ids, None, attention_mask, None, None, pixels
        )
        ids, position_ids, mask, past, embeds, _labels, visual_mask = prepared
        if ids is not None or past is not None:
            raise RuntimeError("EVEv2 native splice did not return direct embeddings")
        return (
            model.model,
            {
                "inputs_embeds": embeds,
                "attention_mask": mask,
                "position_ids": position_ids,
                "visual_token_mask": visual_mask,
            },
            visual_mask.squeeze(-1).bool(),
        )
    raise ValueError(tag)


def sail_native_layer_step(layer, state, attention_mask, position_ids):
    """Run one vendored SAIL decoder block while exposing its native A/V/O.

    This is the block equation in SAIL's ``MistralDecoderLayer.forward`` using
    its actual ``self_attn`` call. It is intentionally not a module hook or a
    reimplementation of SAIL's multimodal RoPE/softmax.
    """
    incoming = state
    normalized = layer.input_layernorm(state)
    values = layer.self_attn.v_proj(normalized).view(
        *normalized.shape[:2], layer.self_attn.num_key_value_heads, layer.self_attn.head_dim
    )
    post_o, probabilities, _ = layer.self_attn(
        hidden_states=normalized,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=None,
        output_attentions=True,
        use_cache=False,
    )
    if probabilities is None:
        raise RuntimeError("SAIL native eager attention did not return probabilities")
    state = incoming + post_o
    state = state + layer.mlp(layer.post_attention_layernorm(state))
    return state, incoming, probabilities, values, post_o


def prepare_sail_native(adapter, images):
    """Build SAIL's official raw-patch embedding and bidirectional-prefix mask."""
    impl = adapter.impl
    batch = len(images)
    pixels = adapter.base_module.image_net_tensor(images, 224)
    patches = (
        pixels.reshape(batch, 3, impl.grid, impl.patch_size, impl.grid, impl.patch_size)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(batch * impl.patch_count, -1)
        .to(impl.device, dtype=torch.bfloat16)
    )
    image_tokens = (
        impl.tokenizer.vis_beg_tok
        + impl.tokenizer.vis_patch_tok * impl.patch_count
        + impl.tokenizer.vis_end_tok
    )
    query = image_tokens + impl.tokenizer.bos_token + f"[INST] {PROMPT} [/INST]"
    encoded = impl.tokenizer(
        [query] * batch, add_special_tokens=False, padding=True, return_tensors="pt"
    ).to(impl.device)
    input_ids = encoded["input_ids"]
    image_mask = input_ids.eq(impl.tokenizer.vis_patch_tok_id)
    vision_indices = torch.full_like(input_ids, -1)
    for row in range(batch):
        vision_indices[row, image_mask[row]] = (
            torch.arange(impl.patch_count, device=impl.device) + row * impl.patch_count
        )
    state = impl.model.model.embed_tokens(input_ids)
    vision = impl.model.model.vis_embed(patches)
    vision = torch.cat([vision, vision.new_zeros(1, vision.shape[-1])])[vision_indices]
    state = state + vision
    length = input_ids.shape[1]
    allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=impl.device))
    allowed[: impl.patch_count + 2, : impl.patch_count + 2] = True
    mask = torch.zeros((batch, 1, length, length), dtype=state.dtype, device=impl.device)
    mask.masked_fill_(~allowed[None, None], torch.finfo(state.dtype).min)
    return state, image_mask, encoded["attention_mask"].bool(), mask, impl._position_ids(input_ids)


def decoder_layers(model):
    for path in ("model.language_model.layers", "language_model.model.layers", "model.layers"):
        value = model
        for name in path.split("."):
            value = getattr(value, name, None)
            if value is None:
                break
        if value is not None:
            return value
    raise RuntimeError("unsupported decoder layout")


def layer_attention(layer):
    return getattr(layer, "self_attn", getattr(layer, "attention", None))


def last_sdpa_probabilities(query, key, attn_mask=None, *, scale=None, **kwargs):
    """Observe the last prefill row of actual SDPA inputs without changing SDPA."""
    if kwargs.get("dropout_p", 0.0):
        raise ValueError("diagnostic requires eval attention without dropout")
    key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    logits = query[..., -1:, :].float() @ key.float().transpose(-1, -2)
    logits *= query.shape[-1] ** -0.5 if scale is None else scale
    if attn_mask is not None:
        mask = attn_mask[..., -1:, :]
        logits = (
            logits.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else logits + mask
        )
    # Last row of square prefill causal attention can see all keys.
    if kwargs.get("is_causal", False) and query.shape[-2] != key.shape[-2]:
        raise ValueError("only square causal prefill is supported")
    return logits.softmax(-1)


def last_flex_probabilities(query, key, block_mask, length, scale):
    """Observe the last *unpadded* query using the kernel's actual mask rule."""
    device = query.device
    allowed = block_mask.mask_mod(
        torch.arange(query.shape[0], device=device)[:, None, None, None],
        torch.arange(query.shape[1], device=device)[None, :, None, None],
        torch.tensor(length - 1, device=device),
        torch.arange(key.shape[-2], device=device)[None, None, None, :],
    )
    weights = last_sdpa_probabilities(query[..., :length, :], key, allowed, scale=scale)
    if torch.count_nonzero(weights[..., length:]):
        raise RuntimeError("native FlexAttention exposes padded keys to the final real query")
    return weights[..., :length]


@contextmanager
def capture_attention_io(layers, native_sdpa=False, native_flex=False):
    captured: dict[int, dict[str, torch.Tensor]] = {i: {} for i in range(len(layers))}
    handles = []
    forwards = []
    for index, layer in enumerate(layers):
        attention = layer_attention(layer)
        if attention is None:
            raise RuntimeError(f"layer {index} has no native attention module")
        value_projection = getattr(attention, "v_proj", None)
        output_projection = getattr(attention, "o_proj", getattr(attention, "dense", None))

        def capture_o(_module, args, output, i=index):
            captured[i]["pre_o"] = args[0].detach()
            captured[i]["post_o"] = output.detach()

        handles.append(
            layer.register_forward_pre_hook(
                lambda _m, args, _kwargs, i=index: captured[i].__setitem__(
                    "residual", args[0].detach()
                ),
                with_kwargs=True,
            )
        )
        handles.append(
            attention.register_forward_pre_hook(
                lambda _m, args, kwargs, i=index: captured[i].__setitem__(
                    "normalized", kwargs.get("hidden_states", args[0] if args else None).detach()
                ),
                with_kwargs=True,
            )
        )
        handles.append(
            attention.register_forward_hook(
                lambda _m, _args, output, i=index: captured[i].__setitem__(
                    "post_o", (output[0] if isinstance(output, tuple) else output).detach()
                )
            )
        )
        if value_projection is not None:
            handles.append(
                value_projection.register_forward_hook(
                    lambda _m, _args, output, i=index: captured[i].__setitem__(
                        "v", output.detach()
                    ),
                )
            )
        if output_projection is not None:
            handles.append(output_projection.register_forward_hook(capture_o))

        original_forward = attention.forward
        forwards.append((attention, original_forward))
        native_module = sys.modules[type(attention).__module__]

        def retain_last_query(
            *args, _forward=original_forward, _index=index, _module=native_module, **kwargs
        ):
            # Single-image unpadded prefill ends in a text query. Returned
            # weights are diagnostics, not inputs to the decoder residual.
            # Clone the slice so output.attentions does not retain every full
            # QxK allocation across all layers (Qwen high-resolution OOM).
            # Wrap the return before HF output-recording hooks observe it.
            if native_flex:
                original_flex = _module.flex_attention
                length = captured[_index]["normalized"].shape[1]

                def observe_flex(query, key, value, **flex_kwargs):
                    if flex_kwargs.get("score_mod") is not None:
                        raise ValueError("score-modified FlexAttention is not supported")
                    captured[_index]["probabilities"] = last_flex_probabilities(
                        query, key, flex_kwargs["block_mask"], length, flex_kwargs["scale"]
                    )
                    captured[_index]["sdpa_values"] = (
                        value[..., :length, :].detach().transpose(1, 2)
                    )
                    return original_flex(query, key, value, **flex_kwargs)

                _module.flex_attention = observe_flex
                try:
                    return _forward(*args, **kwargs)
                finally:
                    _module.flex_attention = original_flex
            if native_sdpa:
                # EVE's eager fallback drops visual routing. Observe its real
                # SDPA call instead, and return the original output unchanged.
                original_sdpa = torch.nn.functional.scaled_dot_product_attention

                def observe(query, key, value, attn_mask=None, **sdpa_kwargs):
                    captured[_index]["probabilities"] = last_sdpa_probabilities(
                        query, key, attn_mask, **sdpa_kwargs
                    )
                    captured[_index]["sdpa_values"] = value.detach().transpose(1, 2)
                    return original_sdpa(query, key, value, attn_mask, **sdpa_kwargs)

                torch.nn.functional.scaled_dot_product_attention = observe
                try:
                    return _forward(*args, **kwargs)
                finally:
                    torch.nn.functional.scaled_dot_product_attention = original_sdpa
            output = _forward(*args, **kwargs)
            if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                raise RuntimeError("native attention did not expose probabilities")
            return (output[0], output[1][..., -1:, :].clone(), *output[2:])

        attention.forward = retain_last_query
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()
        for attention, forward in forwards:
            attention.forward = forward


def fit_probe(features: np.ndarray, labels: np.ndarray, split: np.ndarray) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features[split])
    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=0).fit(
        scaler.transform(features[split]), labels[split]
    )
    return float(classifier.score(scaler.transform(features[~split]), labels[~split]))


def save_extraction(output: Path, results: dict) -> None:
    """Checkpoint expensive extraction before optional CPU-only fitting."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results) + "\n")
    output.with_suffix(".summary.json").write_text(
        json.dumps(
            {
                "protocol": results["protocol"],
                "n_images": len(results["records"]),
                "layerwise_mass": results.get("layerwise_mass", []),
            },
            indent=2,
        )
        + "\n"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tag",
        choices=(
            "llava15_7",
            "qwen25vl_7",
            "sail",
            "neo10_2",
            "neo10_9",
            "neo15_2",
            "neo15_9",
            "mono",
            "eve2",
            "gemma12",
            "fuyu",
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--limit", type=int, help="smoke-only number of examples")
    parser.add_argument(
        "--skip-probes",
        action="store_true",
        help="Save extraction and mass; fit probes separately on CPU",
    )
    return parser.parse_args()


@torch.inference_mode()
def main():
    import imagenet_native_attentive_probe as backbone_module
    from imagenet_native_attentive_probe import (
        MODEL_SPECS,
        HFEncoderBackedAdapter,
        NativeTokenBackbone,
    )
    from PIL import Image

    args = parse_args()
    # Validate data before allocating/loading a multi-billion-parameter model.
    rows = select_imagenet_100x20(args.imagenet_root)
    if args.limit:
        rows = rows[: args.limit]
    spec = MODEL_SPECS[args.tag]
    native = args.tag.startswith("neo") or args.tag in {"sail", "mono", "eve2", "gemma12", "fuyu"}
    observe_sdpa = args.tag in {"eve2", "gemma12", "fuyu"}
    observe_flex = args.tag.startswith("neo15")
    # The reused extractors default to a different object-classification
    # question. Set the instruction before HF/EVE construct their templates.
    backbone_module.PROMPT = PROMPT
    adapter = (
        NativeTokenBackbone(spec, torch.device("cuda"))
        if native
        else HFEncoderBackedAdapter(spec, torch.device("cuda"))
    )
    if args.tag.startswith("neo") or args.tag == "mono":
        old_prompt = adapter.base_module.PROMPT
        if adapter.impl.query.count(old_prompt) != 1:
            raise RuntimeError("native template does not contain exactly one original instruction")
        adapter.impl.query = adapter.impl.query.replace(old_prompt, PROMPT)
    if not native:
        # Eager is required: SDPA does not return probabilities. Fail rather than
        # silently reporting unavailable/placeholder attention.
        for layer in decoder_layers(adapter.model):
            layer.self_attn.config._attn_implementation = "eager"
    records = []
    if args.tag == "sail":
        layers = adapter.model.model.layers
    elif args.tag.startswith("neo") or args.tag == "mono":
        layers = adapter.model.language_model.model.layers
    else:
        layers = decoder_layers(adapter.model)
    if args.tag in {"gemma12", "fuyu"}:
        for layer in layers:
            layer_attention(layer).config._attn_implementation = "sdpa"
    for number, (path, label, split) in enumerate(rows):
        with Image.open(path) as handle:
            images = [handle.convert("RGB")]
            if args.tag == "sail":
                state, image_mask, valid, native_mask, position_ids = prepare_sail_native(
                    adapter, images
                )
            elif native:
                model_body, native_inputs, image_mask = prepare_native(adapter, images, args.tag)
                valid = torch.ones_like(image_mask)
            else:
                encoded, image_mask = adapter.prepare(images)
                valid = encoded.get("attention_mask", torch.ones_like(encoded["input_ids"])).bool()
        layer_rows = []
        text_mask = valid & ~image_mask
        if text_mask.shape[0] != 1 or not text_mask[0, -1]:
            raise RuntimeError("last-query extraction requires an unpadded final text token")
        if args.tag == "sail":
            captured = []
            for layer in layers:
                state, incoming, probabilities, values, post_o = sail_native_layer_step(
                    layer, state, native_mask, position_ids
                )
                captured.append((probabilities[..., -1:, :].clone(), values, post_o, incoming))
        elif not native:
            with capture_attention_io(layers) as capture:
                output = adapter.model.model(
                    **encoded, use_cache=False, output_attentions=True, return_dict=True
                )
            captured = []
            for index, probabilities in enumerate(output.attentions):
                item = capture[index]
                head_dim = item["v"].shape[-1] // layers[index].self_attn.config.num_key_value_heads
                values = item["v"].view(
                    1, -1, layers[index].self_attn.config.num_key_value_heads, head_dim
                )
                captured.append((probabilities, values, item["post_o"], item["residual"]))
        else:
            # Run the actual family model end-to-end. Hooks only observe its
            # normalized input and returned post-O update; native code owns masks,
            # RoPE, visual routing, and the softmax probabilities.
            with capture_attention_io(
                layers, native_sdpa=observe_sdpa, native_flex=observe_flex
            ) as capture:
                output = model_body(
                    **native_inputs,
                    use_cache=False,
                    output_attentions=not (observe_sdpa or observe_flex),
                    return_dict=True,
                )
            probabilities_by_layer = (
                [capture[i]["probabilities"] for i in range(len(layers))]
                if observe_sdpa or observe_flex
                else output.attentions
            )
            if probabilities_by_layer is None or len(probabilities_by_layer) != len(layers):
                raise RuntimeError(f"{args.tag}: native eager path did not expose all attentions")
            captured = []
            for index, probabilities in enumerate(probabilities_by_layer):
                item, attention = capture[index], layer_attention(layers[index])
                if observe_sdpa or observe_flex:
                    values = item["sdpa_values"]
                elif args.tag == "mono":
                    values = internlm_values(attention, item["normalized"])
                else:
                    text_v = attention.v_proj(item["normalized"])
                    values = text_v.view(*text_v.shape[:2], -1, attention.head_dim)
                captured.append((probabilities, values, item["post_o"], item["residual"]))
        for index, (probabilities, values, post_o, incoming) in enumerate(captured):
            attention = layer_attention(layers[index])
            post_o = post_o[:, -probabilities.shape[-2] :]
            if (
                args.tag == "eve2"
                and attention.config.add_moe
                and "self_attn" in attention.config.moe_part
            ):
                image, _other, total = routed_post_o(
                    probabilities,
                    values,
                    image_mask,
                    attention.o_proj,
                    attention.moe_o_proj,
                    image_mask[:, -probabilities.shape[-2] :],
                )
            else:
                projection = (
                    attention.wo
                    if args.tag == "mono"
                    else attention.dense
                    if args.tag == "fuyu"
                    else attention.o_proj
                )
                image, _other, total = reconstruct_post_o(
                    probabilities, values, image_mask, projection
                )
            error = closure_error(total, post_o)
            if error["relative_mae"] > 5e-3:
                raise RuntimeError(f"layer {index} post-O closure failed: {error}")
            eligible = text_mask[:, -probabilities.shape[-2] :]
            queries = torch.zeros_like(eligible)
            # The measured query is the final valid text token in the fixed
            # prefix, never an image query (especially important for EVEv2).
            for batch_row in range(eligible.shape[0]):
                locations = torch.where(eligible[batch_row])[0]
                if not len(locations):
                    raise RuntimeError("fixed prompt has no text query")
                queries[batch_row, locations[-1]] = True
            share = (probabilities * image_mask[:, None, None]).sum(-1).mean(1)
            layer_rows.append(
                {
                    "layer": index,
                    "attention_share": float(share[queries].mean()),
                    "write_ratio": float(
                        (
                            image[queries].float().norm(dim=-1)
                            / incoming[:, -queries.shape[1] :][queries]
                            .float()
                            .norm(dim=-1)
                            .clamp_min(1e-8)
                        ).mean()
                    ),
                    "image_message": image[queries].float().cpu().mean(0).tolist(),
                    "incoming_text_state": incoming[:, -queries.shape[1] :][queries]
                    .float()
                    .cpu()
                    .mean(0)
                    .tolist(),
                    "closure": error,
                }
            )
            if args.skip_probes:
                # The paper supplement needs mass/dependence alongside existing
                # probes, not another multi-GB dump of classification features.
                del layer_rows[-1]["image_message"]
                del layer_rows[-1]["incoming_text_state"]
        records.append({"path": str(path), "label": label, "split": split, "layers": layer_rows})
        print(f"[e7] {number + 1}/{len(rows)}", flush=True)
    results = {
        "protocol": {
            "prompt": PROMPT,
            "selection": "ImageNet val first 100 sorted synsets; first 20 sorted files/class; fit 0:15, heldout 15:20",
            "model": spec.model_id,
            "revision": spec.revision,
            "measured_query": "last valid text token after the fixed prompt in model-native template",
            "attention_observation": "native FlexAttention inputs"
            if observe_flex
            else "native SDPA inputs"
            if observe_sdpa
            else "native eager probability row",
            "source_reconstruction_dtype": "float32",
        },
        "records": records,
    }
    results["layerwise_mass"] = [
        {
            "layer": i + 1,
            "mean_image_mass": float(np.mean([r["layers"][i]["attention_share"] for r in records])),
            "mean_write_ratio": float(np.mean([r["layers"][i]["write_ratio"] for r in records])),
        }
        for i in range(len(layers))
    ]
    if not args.limit and not args.skip_probes:
        fit = np.array([row["split"] == "fit" for row in records])
        labels = np.array([row["label"] for row in records])
        save_extraction(args.output, results)
        results["probe_accuracy"] = []
        for layer in range(len(layers)):
            messages = np.array([row["layers"][layer]["image_message"] for row in records])
            states = np.array([row["layers"][layer]["incoming_text_state"] for row in records])
            results["probe_accuracy"].append(
                {
                    "layer": layer,
                    "image_message": fit_probe(messages, labels, fit),
                    "incoming_text_state": fit_probe(states, labels, fit),
                }
            )
    save_extraction(args.output, results)


if __name__ == "__main__":
    main()
