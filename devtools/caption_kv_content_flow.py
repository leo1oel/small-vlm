"""Measure whether text attention can read *image content* from image K/V.

Unlike an absolute Text->Image attention-mass audit, this diagnostic holds every
text-side hidden state fixed and changes only the image rows from the real image
to an equal-geometry gray image.  At every layer it then reconstructs attention
with the checkpoint's real Q/K/V/O projections, mask, and RoPE.  This separates:

* image-content variation that survives K and V projection;
* changes in attention routing caused by image K;
* image-content messages carried by V;
* suppression or amplification introduced by RoPE; and
* the resulting reference-target logit movement in the pretrained LM basis.

The intervention is local to one attention layer and does not alter or retrain
the checkpoint.  Text queries, text K/V, and the residual stream are identical
between the real/gray reconstructions, so their output difference is caused only
by the current layer's image K/V content.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from PIL import Image
from torch import Tensor
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from vlm.data.dataset import preprocess
from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs
from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.utils import conversation as conversation_lib


@dataclass
class CapturedRun:
    normalized: list[Tensor]
    residual: list[Tensor]
    attention_output: list[Tensor]
    position_embeddings: tuple[Tensor, Tensor]
    attention_mask: Tensor | None
    final_hidden: Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="LABEL=CHECKPOINT",
        help="repeat for each checkpoint",
    )
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    return parser.parse_args()


def parse_models(values: list[str]) -> list[tuple[str, Path]]:
    result: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"model must be LABEL=CHECKPOINT, got {value!r}")
        label, raw_path = value.split("=", 1)
        checkpoint = Path(raw_path).expanduser().resolve()
        if not label or not checkpoint.is_dir():
            raise ValueError(f"invalid model spec {value!r}")
        result.append((label, checkpoint))
    if len({label for label, _ in result}) != len(result):
        raise ValueError("model labels must be unique")
    return result


def reference_inputs(
    model: Any,
    processor: Any,
    reference: str,
    max_target_tokens: int,
) -> tuple[Tensor, Tensor]:
    data_args = _data_args_from_config(model.config)
    sources = [
        [
            {"from": "human", "value": data_args.image_token},
            {"from": "gpt", "value": reference},
        ]
    ]
    encoded = preprocess(sources, processor.tokenizer, data_args, has_image=True)
    # Plain caption rows contain one media sentinel followed by target tokens.
    stop = 1 + max_target_tokens
    return (
        encoded["input_ids"][0][:stop].unsqueeze(0).to(model.device),
        encoded["labels"][0][:stop].unsqueeze(0).to(model.device),
    )


class LayerInputCapture:
    def __init__(self, model: Any):
        self.model = model
        self.normalized: list[Tensor | None] = [None] * len(model.model.layers)
        self.residual: list[Tensor | None] = [None] * len(model.model.layers)
        self.attention_output: list[Tensor | None] = [None] * len(model.model.layers)
        self.position_embeddings: tuple[Tensor, Tensor] | None = None
        self.attention_mask: Tensor | None = None
        self.handles = []
        for index, layer in enumerate(model.model.layers):
            self.handles.append(
                layer.register_forward_pre_hook(self._layer_pre_hook(index), with_kwargs=True)
            )
            self.handles.append(
                layer.self_attn.register_forward_pre_hook(
                    self._attention_pre_hook(index), with_kwargs=True
                )
            )
            self.handles.append(layer.self_attn.register_forward_hook(self._attention_hook(index)))

    @staticmethod
    def _hidden(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Tensor:
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        if not isinstance(hidden, Tensor):
            raise RuntimeError("forward hook did not receive hidden_states")
        return hidden

    def _layer_pre_hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            self.residual[index] = self._hidden(args, kwargs).detach().to("cpu")

        return hook

    def _attention_pre_hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            self.normalized[index] = self._hidden(args, kwargs).detach().to("cpu")
            if self.position_embeddings is None:
                position_embeddings = kwargs.get("position_embeddings")
                if position_embeddings is None:
                    raise RuntimeError("attention hook did not receive position_embeddings")
                self.position_embeddings = tuple(x.detach().to("cpu") for x in position_embeddings)
                passed_mask = kwargs.get("attention_mask")
                self.attention_mask = (
                    passed_mask.detach().to("cpu") if isinstance(passed_mask, Tensor) else None
                )

        return hook

    def _attention_hook(self, index: int):
        def hook(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
            value = output[0] if isinstance(output, tuple) else output
            if not isinstance(value, Tensor):
                raise RuntimeError("attention hook did not receive a tensor output")
            self.attention_output[index] = value.detach().to("cpu")

        return hook

    def finish(self, final_hidden: Tensor) -> CapturedRun:
        if self.position_embeddings is None or any(x is None for x in self.normalized):
            raise RuntimeError("one or more decoder-layer inputs were not captured")
        if any(x is None for x in self.residual):
            raise RuntimeError("one or more decoder residual inputs were not captured")
        if any(x is None for x in self.attention_output):
            raise RuntimeError("one or more attention outputs were not captured")
        return CapturedRun(
            normalized=[x for x in self.normalized if x is not None],
            residual=[x for x in self.residual if x is not None],
            attention_output=[x for x in self.attention_output if x is not None],
            position_embeddings=self.position_embeddings,
            attention_mask=self.attention_mask,
            final_hidden=final_hidden.detach(),
        )

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def run_backbone(model: Any, batch: PreparedBackboneBatch) -> CapturedRun:
    xmodal_mode = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    backbone_mask: Tensor = batch.attention_mask
    if xmodal_mode != "none":
        backbone_mask = model.install_xmodal_masks(
            batch.attention_mask,
            batch.image_block_ids,
            batch.labels,
            None,
        )

    mrope_positions = None
    if bool(getattr(model.config, "vision_distill_transplant", False)):
        if batch.image_position_ids is None:
            raise ValueError("integrated ARM C analysis requires image_position_ids")
        scalar = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        mrope_positions = build_mixed_mrope_position_ids(
            scalar, batch.image_block_ids, batch.image_position_ids
        )

    capture = LayerInputCapture(model)
    model._set_visual_mask(batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype))
    try:
        with torch.inference_mode():
            output = model.model_forward_with_mrope(
                mrope_positions,
                inputs_embeds=batch.inputs_embeds,
                attention_mask=backbone_mask,
                use_cache=False,
                return_dict=True,
            )
        return capture.finish(output.last_hidden_state)
    finally:
        capture.close()
        model._set_visual_mask(None)
        for layer in model.model.layers:
            layer.self_attn._xmodal_mask = None


def target_layout(batch: PreparedBackboneBatch) -> tuple[Tensor, Tensor, Tensor]:
    if batch.labels is None or batch.labels.shape[0] != 1:
        raise ValueError("content-flow analysis requires one labeled row")
    ignore = -100
    shifted = F.pad(batch.labels, (0, 1), value=ignore)[..., 1:]
    valid = shifted[0].ne(ignore) & batch.valid_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    targets = shifted[0, positions]
    text = ~batch.image_mask[0, positions]
    return positions, targets, text


def actual_nll(model: Any, run: CapturedRun, positions: Tensor, targets: Tensor) -> dict[str, Any]:
    with torch.inference_mode():
        logits = model.lm_head(run.final_hidden[0, positions]).float()
        nll = F.cross_entropy(logits, targets, reduction="none")
    bins = {}
    for name, start, stop in (
        ("first_1", 0, 1),
        ("first_8", 0, 8),
        ("tokens_8_32", 8, 32),
        ("tokens_32_plus", 32, int(nll.numel())),
    ):
        stop = min(stop, int(nll.numel()))
        bins[name] = float(nll[start:stop].mean()) if start < stop else None
    return {"mean": float(nll.mean()), "bins": bins, "tokens": int(nll.numel())}


def rms(value: Tensor) -> Tensor:
    return value.float().square().mean().sqrt()


def attention_output(
    module: Any,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    selected_mask: Tensor | None,
) -> tuple[Tensor, Tensor]:
    k = repeat_kv(k, module.num_key_value_groups)
    v = repeat_kv(v, module.num_key_value_groups)
    logits = torch.matmul(q.float(), k.float().transpose(2, 3)) * float(module.scaling)
    if selected_mask is not None:
        if selected_mask.dtype == torch.bool:
            logits.masked_fill_(~selected_mask, float("-inf"))
        else:
            logits.add_(selected_mask.float())
    weights = torch.softmax(logits, dim=-1, dtype=torch.float32)
    heads = torch.matmul(weights, v.float())
    output = module.o_proj(
        heads.transpose(1, 2)
        .reshape(heads.shape[0], heads.shape[2], -1)
        .to(module.o_proj.weight.dtype)
    ).float()
    return output, weights


def selected_mask(
    mask: Tensor | None, positions: Tensor, length: int, device: torch.device
) -> Tensor | None:
    if mask is None:
        causal = torch.ones((length, length), dtype=torch.bool, device=device).tril()
        return causal[positions].view(1, 1, positions.numel(), length)
    mask = mask.to(device)
    if mask.ndim != 4:
        raise ValueError(f"expected a prepared 4D attention mask, got {tuple(mask.shape)}")
    return mask[:, :, positions, :]


def decompose_layer(
    model: Any,
    layer_index: int,
    correct: CapturedRun,
    gray: CapturedRun,
    batch: PreparedBackboneBatch,
    query_positions: Tensor,
    targets: Tensor,
    lm_head_mean: Tensor,
) -> dict[str, float]:
    layer = model.model.layers[layer_index]
    module = layer.self_attn
    device = module.q_proj.weight.device
    hidden_correct = correct.normalized[layer_index].to(device)
    hidden_gray = gray.normalized[layer_index].to(device)
    residual = correct.residual[layer_index].to(device)
    image = batch.image_mask.to(device)
    hybrid = hidden_correct.clone()
    hybrid[image] = hidden_gray[image]
    batch_size, length, _ = hidden_correct.shape
    head_dim = int(module.head_dim)
    hidden_shape = (batch_size, length, -1, head_dim)

    with torch.inference_mode():
        q_pre = module.q_norm(module.q_proj(hidden_correct).view(hidden_shape)).transpose(1, 2)
        kc_pre = module.k_norm(module.k_proj(hidden_correct).view(hidden_shape)).transpose(1, 2)
        kg_pre = module.k_norm(module.k_proj(hybrid).view(hidden_shape)).transpose(1, 2)
        vc = module.v_proj(hidden_correct).view(hidden_shape).transpose(1, 2)
        vg = module.v_proj(hybrid).view(hidden_shape).transpose(1, 2)
        cos, sin = (x.to(device) for x in correct.position_embeddings)
        q, kc = apply_rotary_pos_emb(q_pre, kc_pre, cos, sin)
        _, kg = apply_rotary_pos_emb(q_pre, kg_pre, cos, sin)
        q = q[:, :, query_positions]
        q_pre_selected = q_pre[:, :, query_positions]
        mask = selected_mask(correct.attention_mask, query_positions, length, device)

        out_cc, weight_cc = attention_output(module, q, kc, vc, mask)
        out_cg, _ = attention_output(module, q, kc, vg, mask)
        out_gc, _ = attention_output(module, q, kg, vc, mask)
        out_gg, weight_gg = attention_output(module, q, kg, vg, mask)
        pre_cc, _ = attention_output(module, q_pre_selected, kc_pre, vc, mask)
        pre_gg, _ = attention_output(module, q_pre_selected, kg_pre, vg, mask)

        total = out_cc - out_gg
        k_shapley = 0.5 * ((out_cc - out_gc) + (out_cg - out_gg))
        v_shapley = 0.5 * ((out_cc - out_cg) + (out_gc - out_gg))
        pre_total = pre_cc - pre_gg
        actual_output = (
            correct.attention_output[layer_index][:, query_positions.to("cpu")].to(device).float()
        )
        residual_selected = residual[:, query_positions].float()
        image_keys = image[:, None, None, :]
        mass_cc = (weight_cc * image_keys).sum(dim=-1)
        mass_gg = (weight_gg * image_keys).sum(dim=-1)

        # A cheap local logit lens: how the current layer's image-content message
        # moves the reference target logit, relative to the vocabulary mean,
        # after the model's real final RMSNorm.  No full-vocabulary tensor needed.
        norm = model.model.norm
        with_image = norm((residual_selected + out_cc).to(norm.weight.dtype)).float()
        gray_image = norm((residual_selected + out_gg).to(norm.weight.dtype)).float()
        direction = model.lm_head.weight[targets].float() - lm_head_mean
        target_logit_delta = ((with_image - gray_image) * direction).sum(dim=-1)

        image_k = image[:, None, :, None]
        k_delta = (kc_pre - kg_pre).masked_select(image_k).float()
        v_delta = (vc - vg).masked_select(image_k).float()
        total_rms = rms(total)
        record = {
            "layer": float(layer_index + 1),
            "image_k_content_delta_rms": float(rms(k_delta)),
            "image_v_content_delta_rms": float(rms(v_delta)),
            "attention_image_mass_correct": float(mass_cc.mean()),
            "attention_image_mass_gray": float(mass_gg.mean()),
            "attention_image_mass_content_abs_delta": float((mass_cc - mass_gg).abs().mean()),
            "content_message_rms": float(total_rms),
            "content_message_over_residual": float(
                total_rms / rms(residual_selected).clamp_min(1e-8)
            ),
            "content_message_k_shapley_rms": float(rms(k_shapley)),
            "content_message_v_shapley_rms": float(rms(v_shapley)),
            "content_message_pre_rope_rms": float(rms(pre_total)),
            "rope_content_retention": float(total_rms / rms(pre_total).clamp_min(1e-8)),
            "reference_target_logit_delta": float(target_logit_delta.mean()),
            "reference_target_logit_positive_fraction": float(
                (target_logit_delta > 0).float().mean()
            ),
            "attention_reconstruction_relative_error": float(
                rms(out_cc - actual_output) / rms(actual_output).clamp_min(1e-8)
            ),
            "shapley_reconstruction_relative_error": float(
                rms(total - k_shapley - v_shapley) / total_rms.clamp_min(1e-8)
            ),
        }
    return record


def aggregate(samples: list[dict[str, Any]], num_layers: int) -> list[dict[str, float]]:
    result = []
    for index in range(num_layers):
        rows = [sample["layers"][index] for sample in samples]
        aggregate_row = {"layer": float(index + 1)}
        for key in rows[0]:
            if key == "layer":
                continue
            values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
            aggregate_row[key] = sum(values) / len(values) if values else float("nan")
        result.append(aggregate_row)
    return result


def evaluate_model(
    label: str,
    checkpoint: Path,
    samples: list[dict[str, Any]],
    max_target_tokens: int,
) -> dict[str, Any]:
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    lm_head_mean = model.lm_head.weight.detach().float().mean(dim=0)
    sample_rows = []
    for sample_index, sample in enumerate(samples):
        with Image.open(sample["image_path"]) as source:
            image = source.convert("RGB")
        gray_image = Image.new("RGB", image.size, color=(127, 127, 127))
        input_ids, labels = reference_inputs(
            model, processor, sample["reference"], max_target_tokens
        )
        data_args = _data_args_from_config(model.config)
        prepared = []
        runs = []
        for condition_image in (image, gray_image):
            media = prepare_media_inputs(model, processor, [condition_image], [], data_args)
            batch = prepare_backbone_batch(
                model,
                input_ids,
                torch.ones_like(input_ids),
                labels,
                media,
            )
            prepared.append(batch)
            runs.append(run_backbone(model, batch))
        correct_batch, gray_batch = prepared
        correct_run, gray_run = runs
        if correct_batch.inputs_embeds.shape != gray_batch.inputs_embeds.shape:
            raise RuntimeError("equal-geometry real/gray inputs produced different splice shapes")
        positions, targets, is_text = target_layout(correct_batch)
        text_positions = positions[is_text]
        text_targets = targets[is_text]
        if text_positions.numel() == 0:
            raise RuntimeError("reference produced no supervised text-side queries")
        layers = [
            decompose_layer(
                model,
                layer_index,
                correct_run,
                gray_run,
                correct_batch,
                text_positions,
                text_targets,
                lm_head_mean,
            )
            for layer_index in range(len(model.model.layers))
        ]
        row = {
            "key": sample["key"],
            "reference": sample["reference"],
            "image_tokens": int(correct_batch.image_mask.sum()),
            "target_tokens": int(targets.numel()),
            "text_query_tokens": int(text_positions.numel()),
            "nll_correct": actual_nll(model, correct_run, positions, targets),
            "nll_gray": actual_nll(model, gray_run, positions, targets),
            "layers": layers,
        }
        sample_rows.append(row)
        print(
            f"[{label}] {sample_index + 1:02d}/{len(samples)} {sample['key']} "
            f"nll={row['nll_correct']['mean']:.4f}/{row['nll_gray']['mean']:.4f} "
            f"L28-content={layers[-1]['content_message_rms']:.5f}",
            flush=True,
        )

    result = {
        "label": label,
        "checkpoint": str(checkpoint),
        "model_info": model_info,
        "metrics": {
            "nll_correct": sum(row["nll_correct"]["mean"] for row in sample_rows)
            / len(sample_rows),
            "nll_gray": sum(row["nll_gray"]["mean"] for row in sample_rows) / len(sample_rows),
        },
        "layers": aggregate(sample_rows, len(model.model.layers)),
        "samples": sample_rows,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    result["metrics"]["nll_gray_minus_correct"] = (
        result["metrics"]["nll_gray"] - result["metrics"]["nll_correct"]
    )
    del model, processor, lm_head_mean
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return result


def write_plots(results: dict[str, Any], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("content_message_over_residual", "Content-sensitive message / residual"),
        ("attention_image_mass_correct", "Text→Image attention mass"),
        ("attention_image_mass_content_abs_delta", "Image-content change in attention mass"),
        ("rope_content_retention", "RoPE content-message retention"),
        ("content_message_k_shapley_rms", "K-routing contribution RMS"),
        ("content_message_v_shapley_rms", "V-content contribution RMS"),
        ("reference_target_logit_delta", "Reference target-logit movement"),
        ("reference_target_logit_positive_fraction", "Positive target movement fraction"),
    ]
    figure, axes = plt.subplots(4, 2, figsize=(14, 18), constrained_layout=True)
    for axis, (key, title) in zip(axes.flat, panels, strict=True):
        for label, result in results.items():
            rows = result["layers"]
            axis.plot(
                [row["layer"] for row in rows],
                [row[key] for row in rows],
                marker="o",
                markersize=3,
                label=label,
            )
        axis.set_title(title)
        axis.set_xlabel("Layer")
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    figure.savefig(output_dir / "kv-content-flow.png", dpi=170)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.max_samples <= 0 or args.max_target_tokens <= 1:
        raise ValueError("max-samples must be positive and max-target-tokens must exceed one")
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = []
    for sample in manifest["samples"][: args.max_samples]:
        samples.append(
            {
                **sample,
                "image_path": str((args.eval_set_dir / sample["image"]).resolve()),
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, checkpoint in parse_models(args.model):
        results[label] = evaluate_model(label, checkpoint, samples, args.max_target_tokens)
        (args.output_dir / f"{label}.json").write_text(
            json.dumps(results[label], indent=2, ensure_ascii=False) + "\n"
        )
    write_plots(results, args.output_dir)
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({key: value["metrics"] for key, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
