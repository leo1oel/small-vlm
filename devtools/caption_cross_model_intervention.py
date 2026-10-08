"""Causal ARM-C caption-interface analysis by cross-model activation swaps.

The standalone ARM-C-encoder VLM captions correctly, while the integrated
visual-FFN ARM-C retains probeable vision features but grounds captions weakly.
Both models start from the same Stage-1 ARM-C checkpoint and use the same Qwen
LM width/depth.  This script runs the same image/reference through both models,
then swaps only selected layer-16..28 interface tensors in both directions:

* image residual hidden states at the layer-15 boundary;
* image K and/or V after projection (K is after Qwen's K norm, before RoPE);
* text Q after projection/norm; or
* the complete text-row attention output as a strong positive control.

Correct-vs-shuffled reference NLL is measured after every intervention.  The
reciprocal direction is load-bearing: if the known-good reader can decode the
integrated model's layer-15 image state, that state is usable and the defect is
on the integrated text/attention reader side.  If neither model can read the
other's state, their interfaces have drifted into incompatible coordinates.
No weights are changed or trained.
"""

from __future__ import annotations

import argparse
import gc
import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from PIL import Image
from torch import Tensor

from vlm.data.dataset import preprocess
from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs
from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.utils import conversation as conversation_lib


@dataclass
class Snapshot:
    hidden: dict[int, Tensor] = field(default_factory=dict)
    q: dict[int, Tensor] = field(default_factory=dict)
    k: dict[int, Tensor] = field(default_factory=dict)
    v: dict[int, Tensor] = field(default_factory=dict)
    attention_output: dict[int, Tensor] = field(default_factory=dict)
    final_hidden: Tensor | None = None


@dataclass(frozen=True)
class Intervention:
    hidden_layers: tuple[int, ...] = ()
    q_layers: tuple[int, ...] = ()
    k_layers: tuple[int, ...] = ()
    v_layers: tuple[int, ...] = ()
    attention_output_layers: tuple[int, ...] = ()


UPPER_LAYERS = tuple(range(15, 28))  # zero-based: decoder layers 16..28
INTERVENTIONS = {
    "baseline": Intervention(),
    "image_hidden_after_L15": Intervention(hidden_layers=(15,)),
    "image_hidden_each_L16_28": Intervention(hidden_layers=UPPER_LAYERS),
    "image_K_L16": Intervention(k_layers=(15,)),
    "image_V_L16": Intervention(v_layers=(15,)),
    "image_KV_L16": Intervention(k_layers=(15,), v_layers=(15,)),
    "image_K_L16_28": Intervention(k_layers=UPPER_LAYERS),
    "image_V_L16_28": Intervention(v_layers=UPPER_LAYERS),
    "image_KV_L16_28": Intervention(k_layers=UPPER_LAYERS, v_layers=UPPER_LAYERS),
    "text_Q_image_KV_L16_28": Intervention(
        q_layers=UPPER_LAYERS,
        k_layers=UPPER_LAYERS,
        v_layers=UPPER_LAYERS,
    ),
    "text_attention_output_L16_28": Intervention(attention_output_layers=UPPER_LAYERS),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--integrated-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    return parser.parse_args()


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
    stop = 1 + max_target_tokens
    return (
        encoded["input_ids"][0][:stop].unsqueeze(0).to(model.device),
        encoded["labels"][0][:stop].unsqueeze(0).to(model.device),
    )


def prepare_batch(
    model: Any,
    processor: Any,
    image: Image.Image,
    reference: str,
    max_target_tokens: int,
) -> tuple[PreparedBackboneBatch, Tensor, Tensor]:
    input_ids, labels = reference_inputs(model, processor, reference, max_target_tokens)
    data_args = _data_args_from_config(model.config)
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    batch = prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        labels,
        media,
    )
    return batch, input_ids, labels


class SnapshotCapture:
    def __init__(self, model: Any) -> None:
        self.snapshot = Snapshot()
        self.handles = []
        for index, layer in enumerate(model.model.layers):
            self.handles.append(
                layer.register_forward_pre_hook(self._hidden_hook(index), with_kwargs=True)
            )
            self.handles.append(layer.self_attn.q_norm.register_forward_hook(self._q_hook(index)))
            self.handles.append(layer.self_attn.k_norm.register_forward_hook(self._k_hook(index)))
            self.handles.append(layer.self_attn.v_proj.register_forward_hook(self._v_hook(index)))
            self.handles.append(
                layer.self_attn.register_forward_hook(self._attention_output_hook(index))
            )

    def _hidden_hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            value = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(value, Tensor):
                raise RuntimeError("decoder layer did not receive hidden_states")
            self.snapshot.hidden[index] = value.detach().clone()

        return hook

    def _q_hook(self, index: int):
        def hook(_module: Any, _args: tuple[Any, ...], output: Tensor) -> None:
            self.snapshot.q[index] = output.detach().clone()

        return hook

    def _k_hook(self, index: int):
        def hook(_module: Any, _args: tuple[Any, ...], output: Tensor) -> None:
            self.snapshot.k[index] = output.detach().clone()

        return hook

    def _v_hook(self, index: int):
        def hook(_module: Any, _args: tuple[Any, ...], output: Tensor) -> None:
            self.snapshot.v[index] = output.detach().clone()

        return hook

    def _attention_output_hook(self, index: int):
        def hook(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
            value = output[0] if isinstance(output, tuple) else output
            if not isinstance(value, Tensor):
                raise RuntimeError("attention did not return a tensor output")
            self.snapshot.attention_output[index] = value.detach().clone()

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _replace_rows(recipient: Tensor, donor: Tensor, row_mask: Tensor) -> Tensor:
    if recipient.shape != donor.shape:
        raise ValueError(
            f"cross-model tensor shape mismatch: recipient={tuple(recipient.shape)} "
            f"donor={tuple(donor.shape)}"
        )
    donor = donor.to(device=recipient.device, dtype=recipient.dtype)
    result = recipient.clone()
    result[row_mask] = donor[row_mask]
    return result


class InterventionHooks:
    def __init__(
        self,
        model: Any,
        donor: Snapshot,
        image_mask: Tensor,
        intervention: Intervention,
    ) -> None:
        self.handles = []
        image_mask = image_mask.bool()
        text_mask = ~image_mask
        for index in intervention.hidden_layers:
            layer = model.model.layers[index]
            self.handles.append(
                layer.register_forward_pre_hook(
                    self._hidden_hook(donor.hidden[index], image_mask),
                    with_kwargs=True,
                )
            )
        for index in intervention.q_layers:
            module = model.model.layers[index].self_attn.q_norm
            self.handles.append(
                module.register_forward_hook(self._tensor_hook(donor.q[index], text_mask))
            )
        for index in intervention.k_layers:
            module = model.model.layers[index].self_attn.k_norm
            self.handles.append(
                module.register_forward_hook(self._tensor_hook(donor.k[index], image_mask))
            )
        for index in intervention.v_layers:
            module = model.model.layers[index].self_attn.v_proj
            self.handles.append(
                module.register_forward_hook(self._tensor_hook(donor.v[index], image_mask))
            )
        for index in intervention.attention_output_layers:
            module = model.model.layers[index].self_attn
            self.handles.append(
                module.register_forward_hook(
                    self._attention_hook(donor.attention_output[index], text_mask)
                )
            )

    @staticmethod
    def _hidden_hook(donor: Tensor, mask: Tensor):
        def hook(
            _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            value = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(value, Tensor):
                raise RuntimeError("decoder layer did not receive hidden_states")
            replaced = _replace_rows(value, donor, mask)
            if "hidden_states" in kwargs:
                kwargs = {**kwargs, "hidden_states": replaced}
            else:
                args = (replaced, *args[1:])
            return args, kwargs

        return hook

    @staticmethod
    def _tensor_hook(donor: Tensor, mask: Tensor):
        def hook(_module: Any, _args: tuple[Any, ...], output: Tensor) -> Tensor:
            return _replace_rows(output, donor, mask)

        return hook

    @staticmethod
    def _attention_hook(donor: Tensor, mask: Tensor):
        def hook(_module: Any, _args: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, tuple):
                return (_replace_rows(output[0], donor, mask), *output[1:])
            return _replace_rows(output, donor, mask)

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def run_backbone(
    model: Any,
    batch: PreparedBackboneBatch,
    *,
    capture: bool = False,
    donor: Snapshot | None = None,
    intervention: Intervention | None = None,
) -> Snapshot:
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
            raise ValueError("integrated ARM-C run requires image_position_ids")
        scalar = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        mrope_positions = build_mixed_mrope_position_ids(
            scalar, batch.image_block_ids, batch.image_position_ids
        )

    snapshot_capture = SnapshotCapture(model) if capture else None
    intervention_hooks = None
    if intervention is not None and intervention != INTERVENTIONS["baseline"]:
        if donor is None:
            raise ValueError("a non-baseline intervention requires a donor snapshot")
        intervention_hooks = InterventionHooks(
            model,
            donor,
            batch.image_mask,
            intervention,
        )
    routed_image_mask = batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype)
    model._set_visual_mask(routed_image_mask)
    has_cross_modal_value_adapter = bool(
        getattr(model.config, "cross_modal_value_adapter", False)
    )
    if has_cross_modal_value_adapter:
        model._set_cross_modal_value_image_mask(routed_image_mask, clear_cache=True)
    try:
        with torch.inference_mode():
            output = model.model_forward_with_mrope(
                mrope_positions,
                inputs_embeds=batch.inputs_embeds,
                attention_mask=backbone_mask,
                use_cache=False,
                return_dict=True,
            )
        if snapshot_capture is not None:
            snapshot = snapshot_capture.snapshot
        else:
            snapshot = Snapshot()
        snapshot.final_hidden = output.last_hidden_state.detach().clone()
        return snapshot
    finally:
        model._set_visual_mask(None)
        if has_cross_modal_value_adapter:
            model._set_cross_modal_value_image_mask(None, clear_cache=True)
        if intervention_hooks is not None:
            intervention_hooks.close()
        if snapshot_capture is not None:
            snapshot_capture.close()
        for layer in model.model.layers:
            layer.self_attn._xmodal_mask = None
            layer.self_attn._xmodal_blocked_image_keys = None


def nll_metrics(model: Any, snapshot: Snapshot, batch: PreparedBackboneBatch) -> dict[str, Any]:
    if snapshot.final_hidden is None or batch.labels is None:
        raise ValueError("NLL needs final hidden states and labels")
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    shifted = F.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted[0].ne(ignore_index) & batch.valid_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    targets = shifted[0, positions]
    with torch.inference_mode():
        logits = model.lm_head(snapshot.final_hidden[0, positions]).float()
        nll = F.cross_entropy(logits, targets, reduction="none")
    text_query = ~batch.image_mask[0, positions]
    result = {
        "all": float(nll.mean()),
        "first_1": float(nll[:1].mean()),
        "first_8": float(nll[: min(8, nll.numel())].mean()),
        "target_tokens": float(nll.numel()),
        "by_position": nll.cpu().tolist(),
        "target_ids": targets.cpu().tolist(),
    }
    result["text_queries"] = (
        float(nll[text_query].mean()) if bool(text_query.any()) else float("nan")
    )
    return result


def tensor_cosine(left: Tensor, right: Tensor, mask: Tensor) -> float:
    if left.shape != right.shape:
        raise ValueError(f"cannot compare shapes {tuple(left.shape)} and {tuple(right.shape)}")
    left = left[mask].float().reshape(-1)
    right = right[mask].float().reshape(-1)
    return float(F.cosine_similarity(left, right, dim=0))


def tensor_rms(value: Tensor, mask: Tensor) -> float:
    return float(value[mask].float().square().mean().sqrt())


def match_row_rms(donor: Tensor, recipient: Tensor, mask: Tensor) -> Tensor:
    """Rescale donor image rows to the recipient boundary's aggregate RMS."""
    donor_rms = donor[mask].float().square().mean().sqrt().clamp_min(1e-8)
    recipient_rms = recipient[mask].float().square().mean().sqrt()
    return donor * (recipient_rms / donor_rms).to(donor.dtype)


def interface_similarity(
    encoder: Snapshot,
    integrated: Snapshot,
    image_mask: Tensor,
) -> list[dict[str, float]]:
    text_mask = ~image_mask
    rows = []
    for index in range(28):
        rows.append(
            {
                "layer": float(index + 1),
                "image_hidden_cosine": tensor_cosine(
                    encoder.hidden[index], integrated.hidden[index], image_mask
                ),
                "image_hidden_rms_encoder": tensor_rms(encoder.hidden[index], image_mask),
                "image_hidden_rms_integrated": tensor_rms(integrated.hidden[index], image_mask),
                "image_K_cosine": tensor_cosine(encoder.k[index], integrated.k[index], image_mask),
                "image_V_cosine": tensor_cosine(encoder.v[index], integrated.v[index], image_mask),
                "text_Q_cosine": tensor_cosine(encoder.q[index], integrated.q[index], text_mask),
            }
        )
    return rows


def validate_geometry(
    encoder_batch: PreparedBackboneBatch,
    integrated_batch: PreparedBackboneBatch,
    encoder_ids: Tensor,
    integrated_ids: Tensor,
    encoder_labels: Tensor,
    integrated_labels: Tensor,
) -> None:
    if not torch.equal(encoder_ids.cpu(), integrated_ids.cpu()):
        raise ValueError("encoder and integrated tokenizers produced different input IDs")
    if not torch.equal(encoder_labels.cpu(), integrated_labels.cpu()):
        raise ValueError("encoder and integrated preprocessors produced different labels")
    fields = (
        ("inputs_embeds", encoder_batch.inputs_embeds, integrated_batch.inputs_embeds),
        ("attention_mask", encoder_batch.attention_mask, integrated_batch.attention_mask),
        ("image_mask", encoder_batch.image_mask, integrated_batch.image_mask),
        ("labels", encoder_batch.labels, integrated_batch.labels),
    )
    for name, left, right in fields:
        if left is None or right is None:
            if left is not right:
                raise ValueError(f"{name} exists in only one model")
        elif left.shape != right.shape:
            raise ValueError(
                f"{name} shape differs: encoder={tuple(left.shape)} integrated={tuple(right.shape)}"
            )
    if not torch.equal(encoder_batch.image_mask.cpu(), integrated_batch.image_mask.cpu()):
        raise ValueError("encoder and integrated models place image rows differently")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    recipients = sorted({row["recipient"] for row in rows})
    for recipient in recipients:
        summary[recipient] = {}
        variants = list(
            dict.fromkeys(row["variant"] for row in rows if row["recipient"] == recipient)
        )
        for variant in variants:
            selected = [
                row for row in rows if row["recipient"] == recipient and row["variant"] == variant
            ]
            metrics = {}
            for metric in ("all", "first_1", "first_8", "text_queries"):
                correct = mean(
                    [row["nll"][metric] for row in selected if row["condition"] == "correct"]
                )
                shuffled = mean(
                    [row["nll"][metric] for row in selected if row["condition"] == "shuffled"]
                )
                metrics[metric] = {
                    "correct": correct,
                    "shuffled": shuffled,
                    "shuffled_minus_correct": shuffled - correct,
                }
            summary[recipient][variant] = metrics
    return summary


def aggregate_similarity(samples: list[list[dict[str, float]]]) -> list[dict[str, float]]:
    result = []
    for index in range(28):
        row = {"layer": float(index + 1)}
        for key in samples[0][index]:
            if key == "layer":
                continue
            row[key] = mean([sample[index][key] for sample in samples])
        result.append(row)
    return result


def write_html(summary: dict[str, Any], similarity: list[dict[str, float]], path: Path) -> None:
    cards = []
    for recipient, variants in summary.items():
        rows = []
        for variant, metrics in variants.items():
            all_metrics = metrics["all"]
            text_metrics = metrics["text_queries"]
            rows.append(
                "<tr>"
                f"<td>{html.escape(variant)}</td>"
                f"<td>{all_metrics['correct']:.4f}</td>"
                f"<td>{all_metrics['shuffled_minus_correct']:+.4f}</td>"
                f"<td>{text_metrics['correct']:.4f}</td>"
                f"<td>{text_metrics['shuffled_minus_correct']:+.4f}</td>"
                "</tr>"
            )
        cards.append(
            f"<h2>Recipient: {html.escape(recipient)}</h2>"
            "<table><thead><tr><th>Intervention</th><th>Correct NLL</th>"
            "<th>Shuffle gap</th><th>Text-query NLL</th><th>Text-query shuffle gap</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
    similarity_rows = []
    for row in similarity:
        similarity_rows.append(
            "<tr>"
            f"<td>{int(row['layer'])}</td>"
            f"<td>{row['image_hidden_cosine']:.4f}</td>"
            f"<td>{row['image_K_cosine']:.4f}</td>"
            f"<td>{row['image_V_cosine']:.4f}</td>"
            f"<td>{row['text_Q_cosine']:.4f}</td>"
            "</tr>"
        )
    path.write_text(
        """<!doctype html><meta charset="utf-8"><title>ARM-C cross-model interventions</title>
<style>body{font:15px system-ui;max-width:1200px;margin:auto;padding:24px}table{border-collapse:collapse;margin-bottom:30px}th,td{border:1px solid #bbb;padding:7px 10px;text-align:right}th:first-child,td:first-child{text-align:left}h1,h2{margin-top:28px}code{background:#eee;padding:2px 4px}</style>
<h1>ARM-C caption interface: causal cross-model interventions</h1>
<p>Layer indices are 1-based. A positive shuffled−correct NLL gap indicates image-identity grounding.</p>
"""
        + "".join(cards)
        + "<h2>Unintervened interface similarity</h2>"
        + "<table><thead><tr><th>Layer</th><th>Image H cosine</th><th>Image K cosine</th>"
        + "<th>Image V cosine</th><th>Text Q cosine</th></tr></thead><tbody>"
        + "".join(similarity_rows)
        + "</tbody></table>",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.max_samples <= 0 or args.max_target_tokens < 8:
        raise ValueError("max-samples must be positive and max-target-tokens must be at least 8")
    for checkpoint in (args.encoder_checkpoint, args.integrated_checkpoint):
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    if len(samples) < 2:
        raise ValueError("at least two samples are required for shuffled-image controls")
    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as source:
            images.append(source.convert("RGB"))

    encoder, encoder_processor, encoder_info = load_model(str(args.encoder_checkpoint), bf16=True)
    integrated, integrated_processor, integrated_info = load_model(
        str(args.integrated_checkpoint), bf16=True
    )
    for label, model in (("encoder", encoder), ("integrated", integrated)):
        if str(getattr(model.config, "conversation_version", "")) != "plain":
            raise ValueError(f"{label} checkpoint is not a plain-caption model")
        model.config.loss_chunk_size = 0
    if len(encoder.model.layers) != 28 or len(integrated.model.layers) != 28:
        raise ValueError("analysis expects two 28-layer Qwen models")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]

    rows = []
    similarity_samples = []
    try:
        for sample_index, sample in enumerate(samples):
            for condition, image in (
                ("correct", images[sample_index]),
                ("shuffled", images[(sample_index + 1) % len(images)]),
            ):
                encoder_batch, encoder_ids, encoder_labels = prepare_batch(
                    encoder,
                    encoder_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                integrated_batch, integrated_ids, integrated_labels = prepare_batch(
                    integrated,
                    integrated_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                validate_geometry(
                    encoder_batch,
                    integrated_batch,
                    encoder_ids,
                    integrated_ids,
                    encoder_labels,
                    integrated_labels,
                )
                encoder_snapshot = run_backbone(encoder, encoder_batch, capture=True)
                integrated_snapshot = run_backbone(integrated, integrated_batch, capture=True)
                if condition == "correct":
                    similarity_samples.append(
                        interface_similarity(
                            encoder_snapshot,
                            integrated_snapshot,
                            encoder_batch.image_mask,
                        )
                    )

                pairs = (
                    (
                        "encoder",
                        encoder,
                        encoder_batch,
                        encoder_snapshot,
                        integrated_snapshot,
                    ),
                    (
                        "integrated",
                        integrated,
                        integrated_batch,
                        integrated_snapshot,
                        encoder_snapshot,
                    ),
                )
                for recipient_label, model, batch, baseline, donor in pairs:
                    for variant, intervention in INTERVENTIONS.items():
                        if variant == "baseline":
                            result_snapshot = baseline
                        else:
                            result_snapshot = run_backbone(
                                model,
                                batch,
                                donor=donor,
                                intervention=intervention,
                            )
                        rows.append(
                            {
                                "key": sample["key"],
                                "condition": condition,
                                "recipient": recipient_label,
                                "donor": "integrated"
                                if recipient_label == "encoder"
                                else "encoder",
                                "variant": variant,
                                "image_tokens": int(batch.image_mask.sum()),
                                "nll": nll_metrics(model, result_snapshot, batch),
                            }
                        )

                    # Align actual architecture boundaries rather than equal LM
                    # layer numbers. Encoder hidden[0] is the completed ARM-C +
                    # connector output before Qwen layer 1. Integrated hidden[15]
                    # is the probeable midpoint before layer 16; final_hidden is
                    # the completed integrated visual route (image rows cannot
                    # read caption text under image_encoder mode).
                    if recipient_label == "integrated":
                        aligned = (
                            (
                                "encoder_input_to_integrated_after_L15",
                                15,
                                donor.hidden[0],
                            ),
                        )
                    else:
                        if donor.final_hidden is None:
                            raise RuntimeError("integrated donor has no final hidden state")
                        aligned = (
                            (
                                "integrated_after_L15_to_encoder_input",
                                0,
                                donor.hidden[15],
                            ),
                            (
                                "integrated_final_to_encoder_input",
                                0,
                                donor.final_hidden,
                            ),
                        )
                    for base_name, target_layer, donor_hidden in aligned:
                        for suffix, match_rms in (("direct", False), ("rms_matched", True)):
                            adapted = (
                                match_row_rms(
                                    donor_hidden,
                                    baseline.hidden[target_layer],
                                    batch.image_mask,
                                )
                                if match_rms
                                else donor_hidden
                            )
                            aligned_donor = Snapshot(hidden={target_layer: adapted})
                            result_snapshot = run_backbone(
                                model,
                                batch,
                                donor=aligned_donor,
                                intervention=Intervention(hidden_layers=(target_layer,)),
                            )
                            rows.append(
                                {
                                    "key": sample["key"],
                                    "condition": condition,
                                    "recipient": recipient_label,
                                    "donor": "integrated"
                                    if recipient_label == "encoder"
                                    else "encoder",
                                    "variant": f"{base_name}_{suffix}",
                                    "image_tokens": int(batch.image_mask.sum()),
                                    "nll": nll_metrics(model, result_snapshot, batch),
                                }
                            )

                    if recipient_label == "encoder":
                        # The successful encoder baseline does not expose raw
                        # 1024-wide ARM-C states to Qwen. It first maps them to
                        # SigLIP2's 1152-wide teacher space, then applies a
                        # trained 2-layer 1152->1024 connector. Test that actual
                        # interface on integrated midpoint/final states. This
                        # separates "semantic visual state exists" from "state
                        # already lives in the LM residual coordinate system".
                        encoder_tower = model.model.vision_model
                        encoder_projector = getattr(
                            getattr(encoder_tower, "student", None),
                            "distill_projection",
                            None,
                        )
                        integrated_projector = getattr(
                            integrated,
                            "continued_distill_projection",
                            None,
                        )
                        if encoder_projector is None or integrated_projector is None:
                            raise RuntimeError("mapped intervention needs both Stage-1 projections")
                        connector = model.model.connector
                        mapped_sources = (
                            ("integrated_after_L15", donor.hidden[15]),
                            ("integrated_final", donor.final_hidden),
                        )
                        projectors = (
                            ("frozen_integrated_projection", integrated_projector),
                            ("finetuned_encoder_projection", encoder_projector),
                        )
                        for source_name, source_hidden in mapped_sources:
                            for projection_name, projector in projectors:
                                with torch.inference_mode():
                                    projected = projector(
                                        source_hidden.to(
                                            device=next(projector.parameters()).device,
                                            dtype=next(projector.parameters()).dtype,
                                        )
                                    )
                                    mapped = connector(projected)
                                for suffix, match_rms in (
                                    ("direct", False),
                                    ("rms_matched", True),
                                ):
                                    adapted = (
                                        match_row_rms(
                                            mapped,
                                            baseline.hidden[0],
                                            batch.image_mask,
                                        )
                                        if match_rms
                                        else mapped
                                    )
                                    mapped_donor = Snapshot(hidden={0: adapted})
                                    result_snapshot = run_backbone(
                                        model,
                                        batch,
                                        donor=mapped_donor,
                                        intervention=Intervention(hidden_layers=(0,)),
                                    )
                                    rows.append(
                                        {
                                            "key": sample["key"],
                                            "condition": condition,
                                            "recipient": recipient_label,
                                            "donor": "integrated",
                                            "variant": (
                                                f"{source_name}_via_{projection_name}_and_"
                                                f"encoder_connector_{suffix}"
                                            ),
                                            "image_tokens": int(batch.image_mask.sum()),
                                            "nll": nll_metrics(model, result_snapshot, batch),
                                        }
                                    )
                    else:
                        # Non-causal oracle for the timing question: take this
                        # integrated run's own midpoint/final visual state, map
                        # it through the known-good encoder interface, and feed
                        # it back at the integrated layer-15 boundary. If final
                        # works but midpoint does not, usable LM-space visual
                        # information simply matures too late in the one-pass
                        # visual-FFN stack.
                        if baseline.final_hidden is None:
                            raise RuntimeError("integrated baseline has no final hidden state")
                        encoder_tower = encoder.model.vision_model
                        encoder_projector = getattr(
                            getattr(encoder_tower, "student", None),
                            "distill_projection",
                            None,
                        )
                        integrated_projector = getattr(
                            integrated,
                            "continued_distill_projection",
                            None,
                        )
                        if encoder_projector is None or integrated_projector is None:
                            raise RuntimeError("oracle intervention needs both Stage-1 projections")
                        connector = encoder.model.connector
                        oracle_sources = (
                            ("integrated_after_L15", baseline.hidden[15]),
                            ("integrated_final", baseline.final_hidden),
                        )
                        projectors = (
                            ("frozen_integrated_projection", integrated_projector),
                            ("finetuned_encoder_projection", encoder_projector),
                        )
                        for source_name, source_hidden in oracle_sources:
                            for projection_name, projector in projectors:
                                with torch.inference_mode():
                                    parameter = next(projector.parameters())
                                    mapped = connector(
                                        projector(
                                            source_hidden.to(
                                                device=parameter.device,
                                                dtype=parameter.dtype,
                                            )
                                        )
                                    )
                                for suffix, match_rms in (
                                    ("direct", False),
                                    ("rms_matched", True),
                                ):
                                    adapted = (
                                        match_row_rms(
                                            mapped,
                                            baseline.hidden[15],
                                            batch.image_mask,
                                        )
                                        if match_rms
                                        else mapped
                                    )
                                    mapped_donor = Snapshot(hidden={15: adapted})
                                    result_snapshot = run_backbone(
                                        model,
                                        batch,
                                        donor=mapped_donor,
                                        intervention=Intervention(hidden_layers=(15,)),
                                    )
                                    rows.append(
                                        {
                                            "key": sample["key"],
                                            "condition": condition,
                                            "recipient": recipient_label,
                                            "donor": "integrated-oracle",
                                            "variant": (
                                                f"oracle_{source_name}_via_{projection_name}_and_"
                                                f"encoder_connector_to_integrated_L16_{suffix}"
                                            ),
                                            "image_tokens": int(batch.image_mask.sum()),
                                            "nll": nll_metrics(model, result_snapshot, batch),
                                        }
                                    )
                print(
                    f"[{sample_index + 1:02d}/{len(samples)}] {sample['key']} {condition} "
                    f"seq={encoder_batch.inputs_embeds.shape[1]} "
                    f"image={int(encoder_batch.image_mask.sum())}",
                    flush=True,
                )
    finally:
        del encoder, integrated, encoder_processor, integrated_processor
        gc.collect()
        torch.cuda.empty_cache()

    summary = summarize(rows)
    similarity = aggregate_similarity(similarity_samples)
    result = {
        "encoder_checkpoint": str(args.encoder_checkpoint.resolve()),
        "integrated_checkpoint": str(args.integrated_checkpoint.resolve()),
        "encoder_model_info": encoder_info,
        "integrated_model_info": integrated_info,
        "max_target_tokens": args.max_target_tokens,
        "num_samples": len(samples),
        "summary": summary,
        "interface_similarity": similarity,
        "rows": rows,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    write_html(summary, similarity, args.output_dir / "index.html")
    print(json.dumps(summary, indent=2))
    print(f"results={args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
