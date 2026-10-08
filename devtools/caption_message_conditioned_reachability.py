"""Test a tiny query-conditioned message adapter on held-out caption images.

The post-mix linear diagnostic only observes the image-attention message.  This
test restores the exact post-RoPE text query as a second input and fits the same
zero-output, low-rank multiplicative adapter independently but uniformly at all
decoder layers:

    correction(q, m) = B(SiLU(RMS(q) A_q) * (RMS(m) A_m))

It is trained on real-minus-gray teacher message increments while explicitly
penalizing correction drift on gray/common messages.  Images, not token rows,
form the fit/held-out split.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from caption_message_content_alignment import ExactMessageCapture
from caption_message_linear_reachability import (
    alignment_metrics,
    capture_messages_and_inputs,
    null_correction_metrics,
)
from caption_prefix_trajectory import exact_reference_tokens, prepare_batch, validate_geometry
from PIL import Image
from torch import Tensor, nn

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--activation-cache", type=Path)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--fit-samples", type=int, default=48)
    parser.add_argument("--max-prefix-tokens", type=int, default=8)
    parser.add_argument("--target-scale", type=float, default=0.25)
    parser.add_argument("--ranks", type=int, nargs="+", default=[8, 32])
    parser.add_argument(
        "--architecture",
        choices=("post_mix", "token_cross_attention"),
        default="post_mix",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-images", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--null-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


class ConditionedMessageAdapter(nn.Module):
    """Per-layer low-rank bilinear adapter with a zero-initialized output."""

    def __init__(
        self,
        layers: int,
        query_size: int,
        message_size: int,
        output_size: int,
        rank: int,
    ) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.empty(layers, query_size, rank))
        self.message = nn.Parameter(torch.empty(layers, message_size, rank))
        self.output = nn.Parameter(torch.zeros(layers, rank, output_size))
        nn.init.normal_(self.query, std=query_size**-0.5)
        nn.init.normal_(self.message, std=message_size**-0.5)

    @staticmethod
    def rms_norm(value: Tensor) -> Tensor:
        return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1.0e-6)

    def forward(self, query: Tensor, message: Tensor, _image_mask: Tensor | None = None) -> Tensor:
        query_latent = torch.einsum("nlqd,ldr->nlqr", self.rms_norm(query), self.query)
        message_latent = torch.einsum("nlqd,ldr->nlqr", self.rms_norm(message), self.message)
        joint = F.silu(query_latent) * message_latent
        return torch.einsum("nlqr,lrd->nlqd", joint, self.output)


class TokenCrossAttentionAdapter(nn.Module):
    """Low-rank additive read from the complete image-token set."""

    def __init__(
        self,
        layers: int,
        query_size: int,
        image_size: int,
        output_size: int,
        rank: int,
    ) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.empty(layers, query_size, rank))
        self.key = nn.Parameter(torch.empty(layers, image_size, rank))
        self.value = nn.Parameter(torch.empty(layers, image_size, rank))
        self.output = nn.Parameter(torch.zeros(layers, rank, output_size))
        nn.init.normal_(self.query, std=query_size**-0.5)
        nn.init.normal_(self.key, std=image_size**-0.5)
        nn.init.normal_(self.value, std=image_size**-0.5)

    @staticmethod
    def rms_norm(value: Tensor) -> Tensor:
        return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1.0e-6)

    def forward(
        self, query: Tensor, image_states: Tensor, image_mask: Tensor | None = None
    ) -> Tensor:
        query_latent = torch.einsum("nlqd,ldr->nlqr", self.rms_norm(query), self.query)
        key = torch.einsum("nltd,ldr->nltr", self.rms_norm(image_states), self.key)
        value = torch.einsum("nltd,ldr->nltr", self.rms_norm(image_states), self.value)
        logits = torch.einsum("nlqr,nltr->nlqt", query_latent, key)
        logits = logits / self.query.shape[-1] ** 0.5
        if image_mask is not None:
            logits = logits.masked_fill(
                ~image_mask[:, None, None, :], torch.finfo(logits.dtype).min
            )
        attention = torch.softmax(logits, dim=-1)
        read = torch.einsum("nlqt,nltr->nlqr", attention, value)
        return torch.einsum("nlqr,lrd->nlqd", read, self.output)


def captured_image_states(capture: ExactMessageCapture, image_block_ids: Tensor) -> Tensor:
    """Collect each layer's normalized image rows after a captured forward."""
    image = image_block_ids[0].ge(0)
    rows = []
    for layer in capture.routing.layers:
        hidden_states = layer.get("hidden_states")
        if not isinstance(hidden_states, Tensor):
            raise RuntimeError("attention-message hook did not capture image states")
        rows.append(hidden_states[0, image])
    return torch.stack(rows).float().cpu()


def mean_layer_metrics(message: Tensor, target: Tensor) -> dict[str, float]:
    rows = [
        alignment_metrics(message[:, layer].flatten(0, 1), target[:, layer].flatten(0, 1))
        for layer in range(message.shape[1])
    ]
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def mean_null_metrics(correction: Tensor, target: Tensor) -> dict[str, float]:
    rows = [
        null_correction_metrics(correction[:, layer].flatten(0, 1), target[:, layer].flatten(0, 1))
        for layer in range(correction.shape[1])
    ]
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def evaluate(
    adapter: nn.Module,
    query_real: Tensor,
    query_gray: Tensor,
    input_real: Tensor,
    input_gray: Tensor,
    student_delta: Tensor,
    target: Tensor,
    image_mask: Tensor | None = None,
) -> dict[str, dict[str, float]]:
    adapter.eval()
    with torch.inference_mode():
        correction_real = adapter(query_real, input_real, image_mask)
        correction_gray = adapter(query_gray, input_gray, image_mask)
        prediction = student_delta + correction_real - correction_gray
    return {
        "alignment": mean_layer_metrics(prediction.cpu(), target.cpu()),
        "null": mean_null_metrics(correction_gray.cpu(), target.cpu()),
    }


def normalized_objective(error: Tensor, target: Tensor) -> Tensor:
    scale = target.square().mean(dim=(0, 2, 3), keepdim=True).clamp_min(1.0e-8)
    return (error.square() / scale).mean()


def fit_adapter(
    rank: int,
    tensors: dict[str, Tensor],
    args: argparse.Namespace,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    torch.manual_seed(args.seed + rank)
    device = torch.device("cuda")
    layers = tensors["input_real"].shape[1]
    input_prefix = "input"
    if args.architecture == "token_cross_attention":
        input_prefix = "image_states"
        adapter: nn.Module = TokenCrossAttentionAdapter(
            layers=layers,
            query_size=tensors["query_real"].shape[-1],
            image_size=tensors["image_states_real"].shape[-1],
            output_size=tensors["student_delta"].shape[-1],
            rank=rank,
        ).to(device)
    else:
        adapter = ConditionedMessageAdapter(
            layers=layers,
            query_size=tensors["query_real"].shape[-1],
            message_size=tensors["input_real"].shape[-1],
            output_size=tensors["student_delta"].shape[-1],
            rank=rank,
        ).to(device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    generator = torch.Generator().manual_seed(args.seed)
    history: list[dict[str, Any]] = []
    fit_count = args.fit_samples
    for step in range(1, args.steps + 1):
        indices = torch.randint(
            fit_count, (min(args.batch_images, fit_count),), generator=generator
        )
        keys = (
            "query_real",
            "query_gray",
            f"{input_prefix}_real",
            f"{input_prefix}_gray",
            "student_delta",
            "target",
        )
        if args.architecture == "token_cross_attention":
            keys = (*keys, "image_mask")
        batch = {key: tensors[key][indices].to(device) for key in keys}
        adapter.train()
        image_mask = batch.get("image_mask")
        correction_real = adapter(batch["query_real"], batch[f"{input_prefix}_real"], image_mask)
        correction_gray = adapter(batch["query_gray"], batch[f"{input_prefix}_gray"], image_mask)
        target_correction = batch["target"] - batch["student_delta"]
        content_loss = normalized_objective(
            correction_real - correction_gray - target_correction, batch["target"]
        )
        null_loss = normalized_objective(correction_gray, batch["target"])
        loss = content_loss + args.null_weight * null_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "content_loss": float(content_loss.detach()),
                "null_loss": float(null_loss.detach()),
            }
            history.append(row)
            print(f"rank={rank} " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    return adapter, history


def main() -> None:
    args = parse_args()
    if not 3 <= args.fit_samples < args.max_samples:
        raise ValueError("fit-samples must leave at least one held-out image")
    if args.steps <= 0 or args.batch_images <= 0 or args.null_weight < 0:
        raise ValueError("steps and batch-images must be positive; null-weight must be nonnegative")
    if any(rank <= 0 for rank in args.ranks):
        raise ValueError("ranks must be positive")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    teacher, teacher_processor, teacher_info = load_model(str(args.teacher_checkpoint), bf16=True)
    student, student_processor, student_info = load_model(str(args.student_checkpoint), bf16=True)
    for name, model in (("teacher", teacher), ("student", student)):
        if str(getattr(model.config, "conversation_version", "")) != "plain":
            raise ValueError(f"{name} checkpoint is not a plain-caption model")
        model.config.plain_caption_read_token = True
        model.config.loss_chunk_size = 0
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    captures = {"teacher": ExactMessageCapture(teacher), "student": ExactMessageCapture(student)}
    rows: dict[str, list[Tensor]] = {
        key: []
        for key in (
            "teacher_delta",
            "student_delta",
            "input_real",
            "input_gray",
            "query_real",
            "query_gray",
            "image_states_real",
            "image_states_gray",
        )
    }
    try:
        for index, sample in enumerate(samples, start=1):
            with Image.open(args.eval_set_dir / sample["image"]) as source:
                image = source.convert("RGB")
            gray = Image.new("RGB", image.size, color=(127, 127, 127))
            teacher_ids, teacher_labels = exact_reference_tokens(
                teacher, teacher_processor, sample["reference"], args.max_prefix_tokens
            )
            student_ids, student_labels = exact_reference_tokens(
                student, student_processor, sample["reference"], args.max_prefix_tokens
            )
            if not torch.equal(teacher_ids.cpu(), student_ids.cpu()):
                raise ValueError("teacher/student caption token geometry differs")
            teacher_real_batch = prepare_batch(
                teacher, teacher_processor, image, teacher_ids, teacher_labels
            )
            teacher_gray_batch = prepare_batch(
                teacher, teacher_processor, gray, teacher_ids, teacher_labels
            )
            student_real_batch = prepare_batch(
                student, student_processor, image, student_ids, student_labels
            )
            student_gray_batch = prepare_batch(
                student, student_processor, gray, student_ids, student_labels
            )
            validate_geometry(teacher_real_batch, student_real_batch)
            teacher_real, _, _ = capture_messages_and_inputs(
                teacher, teacher_real_batch, captures["teacher"]
            )
            teacher_gray, _, _ = capture_messages_and_inputs(
                teacher, teacher_gray_batch, captures["teacher"]
            )
            student_real, input_real, query_real = capture_messages_and_inputs(
                student, student_real_batch, captures["student"]
            )
            image_states_real = captured_image_states(
                captures["student"], student_real_batch.image_block_ids
            )
            student_gray, input_gray, query_gray = capture_messages_and_inputs(
                student, student_gray_batch, captures["student"]
            )
            image_states_gray = captured_image_states(
                captures["student"], student_gray_batch.image_block_ids
            )
            rows["teacher_delta"].append(teacher_real - teacher_gray)
            rows["student_delta"].append(student_real - student_gray)
            rows["input_real"].append(input_real)
            rows["input_gray"].append(input_gray)
            rows["query_real"].append(query_real)
            rows["query_gray"].append(query_gray)
            rows["image_states_real"].append(image_states_real)
            rows["image_states_gray"].append(image_states_gray)
            print(f"[{index:03d}/{len(samples):03d}] {sample['key']}", flush=True)
        image_keys = ("image_states_real", "image_states_gray")
        image_lengths = [value.shape[1] for value in rows["image_states_real"]]
        gray_lengths = [value.shape[1] for value in rows["image_states_gray"]]
        if image_lengths != gray_lengths:
            raise RuntimeError("real/gray image token geometry differs")
        max_image_tokens = max(image_lengths)
        tensors = {key: torch.stack(value) for key, value in rows.items() if key not in image_keys}
        for key in image_keys:
            tensors[key] = torch.stack(
                [F.pad(value, (0, 0, 0, max_image_tokens - value.shape[1])) for value in rows[key]]
            )
        tensors["image_mask"] = torch.arange(max_image_tokens).unsqueeze(0) < torch.tensor(
            image_lengths
        ).unsqueeze(1)
        tensors["target"] = tensors.pop("teacher_delta") * args.target_scale
        if args.activation_cache is not None:
            args.activation_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(tensors, args.activation_cache)
            print(f"activation_cache={args.activation_cache.resolve()}", flush=True)
        methods: dict[str, Any] = {}
        input_prefix = "image_states" if args.architecture == "token_cross_attention" else "input"
        for rank in sorted(set(args.ranks)):
            adapter, history = fit_adapter(rank, tensors, args)
            fit_arguments = [
                tensors[key][: args.fit_samples].to("cuda")
                for key in (
                    "query_real",
                    "query_gray",
                    f"{input_prefix}_real",
                    f"{input_prefix}_gray",
                    "student_delta",
                    "target",
                )
            ]
            held_out_arguments = [
                tensors[key][args.fit_samples :].to("cuda")
                for key in (
                    "query_real",
                    "query_gray",
                    f"{input_prefix}_real",
                    f"{input_prefix}_gray",
                    "student_delta",
                    "target",
                )
            ]
            if args.architecture == "token_cross_attention":
                fit_arguments.append(tensors["image_mask"][: args.fit_samples].to("cuda"))
                held_out_arguments.append(tensors["image_mask"][args.fit_samples :].to("cuda"))
            methods[f"rank_{rank}"] = {
                "parameter_count": sum(parameter.numel() for parameter in adapter.parameters()),
                "history": history,
                "fit": evaluate(adapter, *fit_arguments),
                "held_out": evaluate(adapter, *held_out_arguments),
            }
            del adapter
            torch.cuda.empty_cache()
        baseline = {
            "fit": mean_layer_metrics(
                tensors["student_delta"][: args.fit_samples], tensors["target"][: args.fit_samples]
            ),
            "held_out": mean_layer_metrics(
                tensors["student_delta"][args.fit_samples :],
                tensors["target"][args.fit_samples :],
            ),
        }
        result = {
            "teacher_checkpoint": str(args.teacher_checkpoint.resolve()),
            "student_checkpoint": str(args.student_checkpoint.resolve()),
            "teacher_model_info": teacher_info,
            "student_model_info": student_info,
            "num_samples": len(samples),
            "fit_samples": args.fit_samples,
            "held_out_samples": len(samples) - args.fit_samples,
            "max_prefix_tokens": args.max_prefix_tokens,
            "target_scale": args.target_scale,
            "null_weight": args.null_weight,
            "architecture": args.architecture,
            "baseline": baseline,
            "methods": methods,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"baseline": baseline, "methods": methods}, indent=2), flush=True)
        print(f"output={args.output.resolve()}", flush=True)
    finally:
        captures["teacher"].close()
        captures["student"].close()
        del teacher, student
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
