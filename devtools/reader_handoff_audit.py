"""Matched frozen handoff audit including the actual additive reader output."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from attention_bridge_common import (
    AttentionBridgeCapture,
    prepare_backbone_batch,
    run_prepared_backbone,
    text_route,
)
from imagenet_attention_bridge_probe import FIXED_PREFIX

from vlm.data.dataset import tokenizer_multimodal_token
from vlm.inference.eval import _data_args_from_config, load_model

DEFAULT_CAPTURE_LAYERS = frozenset(range(15, 29))


def parse_capture_layers(value: str) -> set[int]:
    """Parse one-based layers such as ``1-14,28``."""
    layers: set[int] = set()
    for item in value.split(","):
        bounds = item.strip().split("-")
        if len(bounds) == 1:
            layers.add(int(bounds[0]))
        elif len(bounds) == 2:
            start, stop = map(int, bounds)
            if start > stop:
                raise argparse.ArgumentTypeError(f"descending layer range: {item}")
            layers.update(range(start, stop + 1))
        else:
            raise argparse.ArgumentTypeError(f"invalid layer range: {item}")
    if not layers or min(layers) < 1:
        raise argparse.ArgumentTypeError("capture layers must be positive")
    return layers


class ReaderCapture(AttentionBridgeCapture):
    """Base image message plus observed reader delta, not a proxy through text O.

    The base is the native attention's image-V part through text O, reconstructed in
    fp32; the delta is what a reader adds to text rows on top of it:

      conditional image reader (one mixed softmax, R-CE, R-AVR) and an independent
          separate reader (R-KVC): the reader's own W_O output, observed;
      source-separated attention (R-SEP, R-TKV): text reads text and image in two
          softmaxes, so the native softmax has no image key (base 0, its image mass 0)
          and the whole visual message is the image-only read through the reader W_O,
          observed (times its output scale, when the reader has one);
      a gained-head reader on the native Q/K/V and O (R-GAIN): the image-only
          renormalization of the same softmax, times each head's gain, through text O,
          reconstructed exactly from the native softmax;
      a reader reusing only the native O: its second O call, observed.

    Every layer checks base plus delta against the real attention output (closure).
    """

    def __init__(self, model, query_mode="last_text", capture_layers=None):
        self.residual = {}
        self.extra = {}
        self.o_calls = defaultdict(list)
        self.write = {}
        self.messages = {}
        self.closure = {}
        self.gain = 1.0
        self.gain_layers = {28}
        self.capture_layers = set(capture_layers or DEFAULT_CAPTURE_LAYERS)
        layer_count = len(model.model.layers)
        if max(self.capture_layers) > layer_count:
            raise ValueError(f"capture layer exceeds model depth {layer_count}")
        super().__init__(
            model,
            query_mode=query_mode,
            collect_features=query_mode == "last_text",
            feature_layers=self.capture_layers,
        )
        self.shared_gain_layers = set()
        # R-JOINT's layers (SMA-66): the native softmax keeps every key, but only its
        # text part goes through the native O; the image part is the reader's own write.
        self.joint_mass_layers = set()
        for index, layer in enumerate(model.model.layers):
            attention = layer.self_attn
            if getattr(attention, "_source_conditional_separate_sources", False):
                for flag, label in (
                    ("_source_conditional_reuse_text_o", "reuse_text_o"),
                    ("_source_conditional_reuse_visual_o", "reuse_visual_o"),
                ):
                    if getattr(attention, flag, False):
                        raise ValueError(f"source-separated {label} needs a different capture")
                if getattr(attention, "_source_shared_reader_o", None) is not None:
                    raise ValueError("source-separated shared_reader_o needs a different capture")
                if getattr(attention, "_source_conditional_joint_mass", False):
                    self.joint_mass_layers.add(index)
                else:
                    self.text_only_layers.add(index)
            self._handles.append(
                layer.register_forward_pre_hook(self._residual_hook(index), with_kwargs=True)
            )
            for name in ("image_reader_o_proj", "conditional_image_o_proj"):
                module = getattr(layer.self_attn, name, None)
                if module is not None:
                    self._handles.append(module.register_forward_hook(self._extra_hook(index)))
            if getattr(layer.self_attn, "_separate_image_reader_reuse_native_o", False):
                if getattr(layer.self_attn, "_separate_image_reader_reuse_native_kv", False):
                    # One O call on native plus gained image-only heads: the delta is
                    # reconstructed from the native softmax (_shared_gain_delta).
                    self.shared_gain_layers.add(index)
                    continue
                self._handles.append(
                    layer.self_attn.o_proj.register_forward_hook(self._o_hook(index))
                )

    def begin(self, batch):
        super().begin(batch)
        self.extra = {}
        self.o_calls = defaultdict(list)
        self.residual = {}
        self.write = {}
        self.messages = {}
        self.closure = {}

    def _residual_hook(self, index):
        def hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            self.residual[index] = self._selected_hidden(hidden).detach()
            if index == 27:
                self.last_full_residual = hidden.detach()

        return hook

    def _extra_hook(self, index):
        def hook(module, args, output):
            self.extra[index] = self._selected_hidden(output).detach()

        return hook

    def _o_hook(self, index):
        def hook(module, args, output):
            self.o_calls[index].append(self._selected_hidden(output).detach())

        return hook

    def _attention_pre_hook(self, index):
        original = super()._attention_pre_hook(index)

        def hook(module, args, kwargs):
            # Explicit .float() does not defeat an enclosing autocast matmul.
            # Keep reconstructed QK/AV accumulation in fp32, like SDPA.
            with torch.autocast("cuda", enabled=False):
                original(module, args, kwargs)
            self.o_calls[index] = []

        return hook

    def _shared_gain_delta(self, module, index, dtype):
        """A gained-head reader's write at the selected queries: each head's image-only
        message (its image-V part over its image mass, the softmax restricted to image
        keys) times the head's gain, through text O."""
        from vlm.models.modeling_vlm import _image_reader_gain

        heads = self.image_head_outputs[index]
        batch, queries, _ = heads.shape
        heads = heads.view(batch, queries, module.config.num_attention_heads, -1)
        mass = self.image_masses[index].transpose(1, 2)[..., None]
        only_image = torch.where(mass > 0, heads / mass.clamp_min(1e-30), 0.0)
        gain = _image_reader_gain(module).float().view(1, 1, -1, 1)
        message = (gain * only_image).reshape(batch, queries, -1)
        delta = text_route(module.o_proj, message.to(dtype)).float()
        return delta[:, 0] if self.query_mode == "last_text" else delta

    def _attention_post_hook(self, index):
        def hook(module, args, output):
            if index not in self.image_outputs or index + 1 not in self.capture_layers:
                return output
            actual = output[0] if isinstance(output, tuple) else output
            selected = self._selected_hidden(actual)
            base_image = self.image_outputs[index]
            base_full = self._pending_full_output[index][0]
            if self.query_mode == "last_text":
                base_image, base_full = base_image[:, 0], base_full[:, 0]
            if index in self.joint_mass_layers:
                # The native O writes the joint softmax's text part alone, so the visual
                # message is the reader's write (the image mass is still the joint one).
                base_full = base_full - base_image
                base_image = torch.zeros_like(base_image)
            delta = self.extra.get(index, torch.zeros_like(selected))
            if index in self.text_only_layers:
                scale = getattr(module, "conditional_image_output_scale", None)
                if scale is not None:
                    delta = delta * scale.to(delta.dtype)
            if index in self.shared_gain_layers:
                delta = self._shared_gain_delta(module, index, selected.dtype)
            if self.o_calls[index]:
                if len(self.o_calls[index]) != 2:
                    raise RuntimeError("shared-O reader must call native O then reader O")
                delta = self.o_calls[index][1]
            total_image = base_image + delta.float()
            error = (selected.float() - (base_full + delta.float())).abs()
            self.closure[index] = float(
                error.mean() / selected.float().abs().mean().clamp_min(1e-8)
            )
            if self.closure[index] > 0.025:
                raise RuntimeError(
                    f"attention decomposition mismatch L{index + 1}: {self.closure[index]}"
                )
            residual = self.residual[index]
            # The whole visual update at the selected queries: the mixed attention's
            # image-V part through text O plus any reader's own output.
            self.messages[index] = total_image.detach()
            self.write[index] = (
                total_image.norm(dim=-1) / residual.float().norm(dim=-1).clamp_min(1e-8)
            ).detach()
            if self.collect_features:
                self.features[f"base_message_{index + 1:02d}"] = base_image
                self.features[f"reader_message_{index + 1:02d}"] = delta.float()
                self.features[f"image_message_{index + 1:02d}"] = total_image
                self.features[f"post_attention_{index + 1:02d}"] = (residual + selected).float()
                if index == 27:
                    self.last_attention = selected.detach()
                    self.last_full_attention = actual.detach()
            if self.gain != 1.0 and index + 1 in self.gain_layers:
                modified = actual.clone()
                changed = selected + (self.gain - 1) * total_image.to(selected.dtype)
                if self.query_mode == "last_text":
                    modified[
                        torch.arange(actual.shape[0], device=actual.device), self.query_indices
                    ] = changed
                else:
                    modified[:, self.query_indices] = changed
                return (modified, *output[1:]) if isinstance(output, tuple) else modified
            return output

        return hook


@torch.inference_mode()
def main():
    from handoff_protocol import (
        atomic_npz,
        bootstrap_mean,
        class_balanced_samples,
        heldout_nearest_centroid,
        loader,
        sha256,
        shared_batch,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--capture-layers",
        type=parse_capture_layers,
        default=set(DEFAULT_CAPTURE_LAYERS),
        help="one-based layers/ranges to save (default: 15-28)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "features.npz").exists():
        raise FileExistsError("refusing to overwrite completed features")
    samples, arrays = class_balanced_samples(
        args.imagenet_root, classes=100, samples_per_class=20, fit_per_class=15
    )
    model, processor, _ = load_model(str(args.checkpoint), bf16=True)
    model.eval().requires_grad_(False)
    data_args = _data_args_from_config(model.config)
    prompt = tokenizer_multimodal_token(
        data_args.image_token + FIXED_PREFIX, processor.tokenizer, data_args, return_tensors="pt"
    ).to(model.device)
    capture = ReaderCapture(model, capture_layers=args.capture_layers)
    parts = defaultdict(list)
    closure = defaultdict(list)
    gains = (0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
    for batch_index, (images, _) in enumerate(loader(samples, args)):
        shared = shared_batch(images, model.device)
        valid = shared["pixel_attention_mask"].bool()
        if model.model.vision_model is None:
            media = {
                "images": [r[m] for r, m in zip(shared["pixel_patches"], valid)],
                "image_position_ids": [r[m] for r, m in zip(shared["image_position_ids"], valid)],
            }
        else:
            media = {
                "images": shared["teacher_patches"].to(next(model.parameters()).dtype),
                "pixel_attention_mask": valid,
                "spatial_shapes": shared["spatial_shapes"],
            }
        ids = prompt[None].expand(images.shape[0], -1)
        batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            run_prepared_backbone(model, batch, capture)
        for key, value in capture.features.items():
            if not key.startswith(("value_tokens", "value_available")):
                parts[key].append(
                    value.cpu().float()
                    if key.startswith("attention_image_mass_")
                    else value.cpu().half()
                )
        for index, value in capture.write.items():
            parts[f"write_{index + 1:02d}"].append(value.cpu())
            closure[index].append(capture.closure[index])
        layer = model.model.layers[27]
        for gain in gains if 28 in args.capture_layers else ():
            # Preserve the original GEMM dimensions: selected-row-only replay
            # changes bf16 rounding even at gain=1.
            modified = capture.last_full_attention.clone()
            if gain != 1:
                message = capture.features["image_message_28"].to(modified.dtype)
                modified[
                    torch.arange(modified.shape[0], device=modified.device), capture.query_indices
                ] += (gain - 1) * message
            post = capture.last_full_residual + modified
            with torch.autocast("cuda", dtype=torch.bfloat16):
                replay = post + text_route(
                    layer.mlp, text_route(layer.post_attention_layernorm, post)
                )
            replay = capture._selected_hidden(replay)
            if gain == 1:
                torch.testing.assert_close(
                    replay.float(), capture.features["text_hidden_28"], atol=0, rtol=0
                )
            parts[f"gain_{gain:g}"].append(replay.cpu().half())
        print(f"batch {batch_index + 1}/125", flush=True)
    capture.close()
    arrays.update({k: torch.cat(v).numpy() for k, v in parts.items()})
    atomic_npz(args.output / "features.npz", arrays)
    summary = {
        "checkpoint": str(args.checkpoint),
        "config_sha256": sha256(args.checkpoint / "config.json"),
        "protocol": "original 100 classes x20 images, first15 fit last5 held out; original shared256-patch preprocessing; fixed A photo of; gain only last prefix text query at L28; probes refitted independently per state/gain",
        "capture_layers": sorted(args.capture_layers),
        "write_denominator": "true decoder residual stream entering each layer at the selected text query",
        "closure_max_relative_mae": max(max(v) for v in closure.values()),
        "metrics": {},
    }
    fit = arrays["split"] == "fit"
    for key, value in arrays.items():
        if key.startswith(
            (
                "image_message",
                "base_message",
                "reader_message",
                "post_attention",
                "text_hidden",
                "gain_",
            )
        ):
            per_class, acc = heldout_nearest_centroid(value, arrays["local_label"], fit)
            summary["metrics"][key] = {
                "accuracy": acc,
                "class_accuracy": per_class.tolist(),
                **bootstrap_mean(per_class, seed=20260906, resamples=10000),
            }
        elif key.startswith(("write_", "attention_image_mass_")):
            summary["metrics"][key] = {
                "mean": float(value.mean()),
                "median": float(np.median(value)),
            }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
