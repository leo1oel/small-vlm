"""Greedy caption generation under a frozen L28 image-message gain intervention."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from caption_visual_coordinate_map import load_samples, open_image
from torch import Tensor
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from vlm.inference.eval import generate_response, load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gain", type=float, required=True)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def rms(value: Tensor) -> Tensor:
    return value.float().pow(2).mean(dim=-1).sqrt()


class L28ImageMessageGain:
    """Scale the image-token contribution for cached text-side L28 queries.

    A generation call has one multimodal prefill followed by one-token cached
    decode calls. The plain caption prefill contains image rows only, so changing
    it would alter the visual writer rather than test text-side readout. The hook
    therefore leaves prefill untouched and changes each one-row decode call,
    preserving image states, non-image attention, caches, and all model weights.
    """

    def __init__(self, model: Any, gain: float, layer: int = 28) -> None:
        if gain < 0 or not torch.isfinite(torch.tensor(gain)):
            raise ValueError("gain must be finite and non-negative")
        if layer < 1 or layer > len(model.model.layers):
            raise ValueError(f"invalid layer {layer}")
        self.model = model
        self.gain = float(gain)
        self.layer_index = layer - 1
        self.module = model.model.layers[self.layer_index].self_attn
        self.image_mask: Tensor | None = None
        self.pending: dict[str, Any] | None = None
        self.active = False
        self.call_diagnostics: list[dict[str, float | int]] = []
        self.pre_handle = self.module.register_forward_pre_hook(
            self._pre_hook, with_kwargs=True
        )
        self.post_handle = self.module.register_forward_hook(
            self._post_hook, with_kwargs=True
        )

    def close(self) -> None:
        self.pre_handle.remove()
        self.post_handle.remove()

    def begin(self) -> None:
        if self.active or self.pending is not None:
            raise RuntimeError("gain hook was already active")
        self.image_mask = None
        self.call_diagnostics = []
        self.active = True

    def abort(self) -> None:
        """Clear per-call state without masking the generation exception."""
        self.image_mask = None
        self.pending = None
        self.call_diagnostics = []
        self.active = False

    def end(self) -> dict[str, Any]:
        if not self.active or self.pending is not None:
            raise RuntimeError("gain hook did not finish cleanly")
        self.active = False
        if self.image_mask is None or not self.call_diagnostics:
            raise RuntimeError("generation never exposed a multimodal L28 prefill")
        errors = [float(row["reconstruction_relative_mae"]) for row in self.call_diagnostics]
        if max(errors) > 0.05:
            raise RuntimeError(f"L28 attention reconstruction error is too high: {max(errors):.4f}")
        return {
            "attention_calls": len(self.call_diagnostics),
            "prefill_calls": sum(int(row["query_length"]) > 1 for row in self.call_diagnostics),
            "decode_calls": sum(int(row["query_length"]) == 1 for row in self.call_diagnostics),
            "prefill_length": int(self.image_mask.shape[1]),
            "image_tokens": int(self.image_mask.sum()),
            "mean_reconstruction_relative_mae": sum(errors) / len(errors),
            "max_reconstruction_relative_mae": max(errors),
            "mean_image_message_over_full_attention": sum(
                float(row["image_message_over_full_attention"])
                for row in self.call_diagnostics
            )
            / len(self.call_diagnostics),
        }

    def _routing_mask(self, hidden: Tensor) -> Tensor | None:
        routed = getattr(self.model.model, "_visual_routed_modules", ())
        for candidate in routed:
            mask = getattr(candidate, "_visual_mask", None)
            if isinstance(mask, Tensor) and mask.shape == (*hidden.shape[:2], 1):
                return mask[..., 0].bool()
        return None

    def _pre_hook(
        self,
        module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        if not self.active:
            return
        if self.pending is not None:
            raise RuntimeError("nested L28 attention calls are unsupported")
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        position_embeddings = kwargs.get(
            "position_embeddings", args[1] if len(args) > 1 else None
        )
        if not isinstance(hidden, Tensor) or position_embeddings is None:
            raise RuntimeError("L28 attention hook missed hidden states or RoPE embeddings")
        routing_mask = self._routing_mask(hidden)
        if routing_mask is not None:
            if self.image_mask is not None:
                raise RuntimeError("generation exposed more than one multimodal prefill")
            if not bool(routing_mask.any()):
                raise RuntimeError("prefill routing mask contains no image rows")
            self.image_mask = routing_mask.detach().clone()
        elif self.image_mask is None:
            raise RuntimeError("first L28 attention call did not expose the image-token mask")

        input_shape = hidden.shape[:-1]
        hidden_shape = (*input_shape, -1, int(module.head_dim))
        query = module.q_norm(module.q_proj(hidden).view(hidden_shape)).transpose(1, 2)
        key = module.k_norm(module.k_proj(hidden).view(hidden_shape)).transpose(1, 2)
        value = module.v_proj(hidden).view(hidden_shape).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        override = getattr(module, "_xmodal_mask", None)
        self.pending = {
            "query": query,
            "current_key": key,
            "current_value": value,
            "attention_mask": kwargs.get("attention_mask", args[2] if len(args) > 2 else None),
            "override_mask": override,
            "past_key_values": kwargs.get("past_key_values"),
        }

    @staticmethod
    def _select_mask(
        override: Tensor | None,
        passed: Tensor | None,
        query_length: int,
        key_length: int,
    ) -> Tensor | None:
        mask = None
        if isinstance(override, Tensor) and override.shape[-2:] == (
            query_length,
            key_length,
        ):
            mask = override
        elif isinstance(passed, Tensor) and passed.shape[-1] == key_length:
            mask = passed
        if mask is None:
            return None
        if mask.shape[-2] not in (1, query_length):
            raise RuntimeError(f"unexpected attention mask shape: {tuple(mask.shape)}")
        return mask[..., -1:, :]

    def _cached_states(self, pending: dict[str, Any]) -> tuple[Tensor, Tensor]:
        cache = pending["past_key_values"]
        if cache is None:
            return pending["current_key"], pending["current_value"]
        layers = getattr(cache, "layers", None)
        if layers is None or len(layers) <= self.layer_index:
            raise RuntimeError("generation cache does not expose the L28 layer")
        layer = layers[self.layer_index]
        key = getattr(layer, "keys", None)
        value = getattr(layer, "values", None)
        if not isinstance(key, Tensor) or not isinstance(value, Tensor):
            raise RuntimeError("generation cache did not retain L28 K/V tensors")
        return key, value

    def _post_hook(
        self,
        module: Any,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        output: Any,
    ) -> Any:
        if not self.active:
            return output
        pending, self.pending = self.pending, None
        if pending is None or self.image_mask is None:
            raise RuntimeError("L28 post-hook has no matching pre-hook state")
        actual = output[0] if isinstance(output, tuple) else output
        key, value = self._cached_states(pending)
        key = repeat_kv(key, int(module.num_key_value_groups))
        value = repeat_kv(value, int(module.num_key_value_groups))
        query = pending["query"][:, :, -1:, :]
        logits = torch.matmul(query.float(), key.float().transpose(2, 3))
        logits.mul_(float(module.scaling))
        mask = self._select_mask(
            pending["override_mask"],
            pending["attention_mask"],
            int(pending["query"].shape[2]),
            int(key.shape[2]),
        )
        if mask is not None:
            if mask.dtype == torch.bool:
                logits.masked_fill_(~mask, float("-inf"))
            else:
                logits.add_(mask.float())
        weights = torch.softmax(logits, dim=-1, dtype=torch.float32)
        image_keys = torch.zeros(
            (self.image_mask.shape[0], 1, 1, key.shape[2]),
            dtype=torch.bool,
            device=key.device,
        )
        image_keys[..., : self.image_mask.shape[1]] = self.image_mask[:, None, None, :]
        image_heads = torch.matmul(weights * image_keys, value.float())
        full_heads = torch.matmul(weights, value.float())
        width = int(module.config.num_attention_heads * module.head_dim)
        image_message = module.o_proj(
            image_heads.transpose(1, 2).reshape(actual.shape[0], 1, width).to(actual.dtype)
        )
        reconstructed = module.o_proj(
            full_heads.transpose(1, 2).reshape(actual.shape[0], 1, width).to(actual.dtype)
        )
        actual_last = actual[:, -1:]
        reconstruction_error = (reconstructed.float() - actual_last.float()).abs().mean()
        reconstruction_scale = actual_last.float().abs().mean().clamp_min(1.0e-12)
        relative_mae = float(reconstruction_error / reconstruction_scale)
        message_ratio = float(
            (rms(image_message) / rms(actual_last).clamp_min(1.0e-12)).mean()
        )
        self.call_diagnostics.append(
            {
                "query_length": int(pending["query"].shape[2]),
                "key_length": int(key.shape[2]),
                "reconstruction_relative_mae": relative_mae,
                "image_message_over_full_attention": message_ratio,
            }
        )
        query_length = int(pending["query"].shape[2])
        if self.gain == 1.0 or query_length > 1:
            return output
        modified = actual.clone()
        modified[:, -1:] = modified[:, -1:] + (self.gain - 1.0) * image_message.to(
            actual.dtype
        )
        if isinstance(output, tuple):
            return (modified, *output[1:])
        return modified


def generate(
    model: Any,
    processor: Any,
    intervention: L28ImageMessageGain,
    image: Any,
    max_new_tokens: int,
) -> tuple[str, dict[str, Any]]:
    intervention.begin()
    try:
        caption = generate_response(
            model,
            processor,
            query="<image>",
            images=image,
            conv_mode="plain",
            temperature=0.0,
            max_new_tokens=max_new_tokens,
        )
    except BaseException:
        intervention.abort()
        raise
    diagnostics = intervention.end()
    return caption, diagnostics


def main() -> None:
    args = parse_args()
    if args.max_samples < 2 or args.max_new_tokens < 1:
        raise ValueError("max-samples must be >=2 and max-new-tokens must be positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    checkpoint = args.checkpoint.resolve()
    eval_set = args.eval_set_dir.resolve()
    samples = load_samples(eval_set, args.max_samples)
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    model.requires_grad_(False)
    images = [open_image(eval_set, sample) for sample in samples]
    intervention = L28ImageMessageGain(model, args.gain)
    rows = []
    started = time.monotonic()
    try:
        for index, sample in enumerate(samples):
            shuffled_index = (index + 1) % len(samples)
            correct, correct_diagnostics = generate(
                model,
                processor,
                intervention,
                images[index],
                args.max_new_tokens,
            )
            shuffled, shuffled_diagnostics = generate(
                model,
                processor,
                intervention,
                images[shuffled_index],
                args.max_new_tokens,
            )
            rows.append(
                {
                    "key": sample["key"],
                    "shuffled_key": samples[shuffled_index]["key"],
                    "reference": sample["reference"],
                    "all_references": sample.get("all_references", [sample["reference"]]),
                    "correct": correct,
                    "shuffled": shuffled,
                    "correct_diagnostics": correct_diagnostics,
                    "shuffled_diagnostics": shuffled_diagnostics,
                }
            )
            print(
                f"[{index + 1:03d}/{len(samples)}] {sample['key']} "
                f"correct={correct[:120]!r} shuffled={shuffled[:120]!r}",
                flush=True,
            )
    finally:
        intervention.close()
    normalized_pairs = [
        (" ".join(row["correct"].lower().split()), " ".join(row["shuffled"].lower().split()))
        for row in rows
    ]
    result = {
        "experiment": "frozen_native_l28_image_message_gain_greedy_generation",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint / "model.safetensors"),
        "eval_manifest": str(eval_set / "manifest.json"),
        "eval_manifest_sha256": sha256(eval_set / "manifest.json"),
        "script_sha256": sha256(Path(__file__)),
        "model_info": model_info,
        "gain": args.gain,
        "layer": 28,
        "intervention": (
            "Leave the image-only prefill unchanged. For every cached text decode query, "
            "replace the L28 attention output A with A + (gain - 1) times the "
            "reconstructed contribution from image-token keys/values; preserve image "
            "states, the cache, non-image contribution, all weights, and all other layers."
        ),
        "decoding": {
            "kind": "greedy",
            "query": "<image>",
            "conversation": "plain",
            "max_new_tokens": args.max_new_tokens,
        },
        "samples": len(rows),
        "shuffle": "fixed cyclic next sample",
        "correct_shuffled_changed_fraction": sum(left != right for left, right in normalized_pairs)
        / len(normalized_pairs),
        "empty_correct_fraction": sum(not left for left, _ in normalized_pairs) / len(rows),
        "empty_shuffled_fraction": sum(not right for _, right in normalized_pairs) / len(rows),
        "elapsed_seconds": time.monotonic() - started,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({key: result[key] for key in ("gain", "samples", "correct_shuffled_changed_fraction", "empty_correct_fraction", "elapsed_seconds")}, indent=2))
    print(f"result={args.output.resolve()}")


if __name__ == "__main__":
    main()
