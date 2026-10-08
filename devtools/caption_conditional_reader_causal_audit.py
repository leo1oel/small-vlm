"""Causally localize correct lexical evidence in the Conditional Reader.

For each manually verified, one-token visual word in the fixed functionality
set, this audit runs the normalized Conditional Reader on the real image and on
an equal-geometry gray image under the same teacher-forced prefix.  It then
replaces the real image's conditional-reader output with the gray output at the
exact text query that predicts the visual word.  Replacement is tested one
selected layer at a time and jointly at all layers.

The intervention removes image-specific reader content without changing Q/K,
the mixed attention output, image rows, text rows at other query positions, or
any model parameter.  Positive ``baseline_minus_patched`` margins mean that the
removed image-specific reader output causally supported the correct word over
the checkpoint's strongest non-gold competitor.  This is a fixed-set causal
diagnostic, not a population benchmark or a training objective.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from caption_content_lexical_lens import checkpoint_provenance, select_targets, sha256
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image
from torch import Tensor, nn

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib

DEFAULT_LAYERS = (1, 8, 15, 22, 28)


def parse_layers(value: str) -> tuple[int, ...]:
    try:
        layers = tuple(int(item) for item in value.split(",") if item)
    except ValueError as error:
        raise argparse.ArgumentTypeError("layers must be comma-separated integers") from error
    if not layers or len(set(layers)) != len(layers) or any(layer <= 0 for layer in layers):
        raise argparse.ArgumentTypeError("layers must be unique positive integers")
    return layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--layers",
        type=parse_layers,
        default=DEFAULT_LAYERS,
        help="one-based layers to patch individually (default: 1,8,15,22,28)",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260902)
    return parser.parse_args()


def bootstrap(values: list[float], *, resamples: int, seed: int) -> dict[str, Any]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if not finite.size:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    sampled = finite[rng.integers(0, finite.size, (resamples, finite.size))].mean(axis=1)
    return {
        "n": int(finite.size),
        "mean": float(finite.mean()),
        "ci95_low": float(np.quantile(sampled, 0.025)),
        "ci95_high": float(np.quantile(sampled, 0.975)),
        "positive_fraction": float((finite > 0).mean()),
    }


def visual_targets(path: Path, expected_keys: set[str]) -> tuple[dict[str, set[str]], Any]:
    payload = json.loads(path.read_text())
    targets = {
        str(row["key"]): {
            str(word).lower()
            for region in row.get("regions", [])
            for word in region.get("target_words", [])
        }
        for row in payload.get("samples", [])
    }
    if set(targets) != expected_keys:
        raise ValueError(
            "target manifest keys differ from the evaluation set: "
            f"missing={sorted(expected_keys - set(targets))}, "
            f"extra={sorted(set(targets) - expected_keys)}"
        )
    return targets, payload


def prepare_batch(
    model: Any,
    processor: Any,
    image: Image.Image,
    input_ids: Tensor,
    labels: Tensor,
    data_args: Any,
) -> PreparedBackboneBatch:
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    return prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        labels,
        media,
    )


def target_position(
    model: Any,
    processor: Any,
    reference: str,
    batch: PreparedBackboneBatch,
    allowed_words: set[str],
) -> tuple[dict[str, Any], Tensor, Tensor, list[dict[str, Any]]]:
    targets, ledger = select_targets(reference, processor.tokenizer, allowed_words)
    if len(targets) != 1:
        raise ValueError(f"expected exactly one strict visual target, got {len(targets)}")
    if batch.labels is None:
        raise RuntimeError("multimodal splice dropped teacher-forced labels")
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    shifted = torch.nn.functional.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
    valid_positions = (shifted[0].ne(ignore_index) & batch.valid_mask[0]).nonzero(as_tuple=True)[0]
    target = targets[0]
    reference_ids = processor.tokenizer(reference, add_special_tokens=False)["input_ids"]
    if target["reference_token_index"] >= len(valid_positions):
        raise RuntimeError("visual target falls outside teacher-forced labels")
    position = valid_positions[target["reference_token_index"]].view(1)
    target_id = shifted[0, position]
    if int(target_id.item()) != int(target["token_ids"][0]):
        raise RuntimeError(
            "visual target does not align with teacher-forced labels: "
            f"word={target['word']!r}, expected={target['token_ids'][0]}, "
            f"actual={int(target_id.item())}, reference_tokens={len(reference_ids)}"
        )
    if bool(batch.image_mask[0, position].any()):
        raise RuntimeError("visual target predictor unexpectedly lies on an image row")
    return target, position, target_id, ledger


def reader_modules(model: Any) -> list[nn.Module]:
    mode = str(getattr(model.config, "source_routed_attention_mode", "none") or "none")
    if mode != "conditional_image_reader":
        raise ValueError(f"expected normalized conditional_image_reader checkpoint, got {mode!r}")
    if bool(getattr(model.config, "source_conditional_preserve_image_mass", False)):
        raise ValueError("causal audit requires the normalized, not mass-preserving, reader")
    if bool(getattr(model.config, "source_conditional_query_gate", False)):
        raise ValueError("causal audit requires the ungated Conditional Reader")
    modules = []
    for depth, layer in enumerate(model.model.layers, 1):
        module = getattr(layer.self_attn, "conditional_image_o_proj", None)
        if not isinstance(module, nn.Module):
            raise RuntimeError(f"layer {depth} lacks conditional_image_o_proj")
        modules.append(module)
    return modules


class ReaderOutputCapture:
    def __init__(self, modules: list[nn.Module]) -> None:
        self.outputs: list[Tensor | None] = [None] * len(modules)
        self.handles = [
            module.register_forward_hook(self._hook(index)) for index, module in enumerate(modules)
        ]

    def _hook(self, index: int):
        def hook(_module: nn.Module, _args: tuple[Any, ...], output: Tensor) -> None:
            self.outputs[index] = output.detach().clone()

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def finish(self) -> list[Tensor]:
        if any(output is None for output in self.outputs):
            raise RuntimeError("failed to capture every conditional reader output")
        return [output for output in self.outputs if output is not None]


class ReaderOutputPatch:
    def __init__(
        self,
        modules: list[nn.Module],
        donor_outputs: list[Tensor],
        positions: Tensor,
        layers: tuple[int, ...],
    ) -> None:
        if len(modules) != len(donor_outputs):
            raise ValueError("conditional reader and donor depths differ")
        self.handles = []
        for layer in layers:
            index = layer - 1
            self.handles.append(
                modules[index].register_forward_hook(self._hook(donor_outputs[index], positions))
            )

    @staticmethod
    def _hook(donor: Tensor, positions: Tensor):
        def hook(_module: nn.Module, _args: tuple[Any, ...], output: Tensor) -> Tensor:
            if output.shape != donor.shape:
                raise RuntimeError(
                    "real and gray conditional reader shapes differ: "
                    f"real={tuple(output.shape)}, gray={tuple(donor.shape)}"
                )
            patched = output.clone()
            selected = positions.to(output.device)
            patched[0, selected] = donor.to(device=output.device, dtype=output.dtype)[0, selected]
            return patched

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def run_and_capture(
    model: Any,
    batch: PreparedBackboneBatch,
    modules: list[nn.Module],
) -> tuple[Tensor, list[Tensor]]:
    capture = ReaderOutputCapture(modules)
    try:
        with torch.inference_mode():
            hidden = run_backbone(model, batch)
    finally:
        capture.close()
    return hidden, capture.finish()


def run_with_patch(
    model: Any,
    batch: PreparedBackboneBatch,
    modules: list[nn.Module],
    donor_outputs: list[Tensor],
    positions: Tensor,
    layers: tuple[int, ...],
) -> Tensor:
    patch = ReaderOutputPatch(modules, donor_outputs, positions, layers)
    try:
        with torch.inference_mode():
            return run_backbone(model, batch)
    finally:
        patch.close()


def token_scores(
    model: Any,
    hidden: Tensor,
    position: Tensor,
    gold_id: Tensor,
    competitor_id: Tensor | None = None,
) -> tuple[dict[str, float | int], Tensor]:
    with torch.inference_mode():
        logits = model.lm_head(hidden[0, position]).float().squeeze(0)
        gold = int(gold_id.item())
        if competitor_id is None:
            non_gold = logits.clone()
            non_gold[gold] = float("-inf")
            competitor_id = non_gold.argmax().view(1)
        competitor = int(competitor_id.item())
        log_probs = logits.log_softmax(dim=-1)
        gold_logit = logits[gold]
        return (
            {
                "gold_log_probability": float(log_probs[gold]),
                "gold_vs_competitor_logit_margin": float(gold_logit - logits[competitor]),
                "gold_vocabulary_rank": int(logits.gt(gold_logit).sum()) + 1,
                "competitor_token_id": competitor,
            },
            competitor_id,
        )


def causal_delta(
    baseline: dict[str, float | int], patched: dict[str, float | int]
) -> dict[str, float]:
    return {
        "baseline_minus_patched_gold_log_probability": float(
            baseline["gold_log_probability"] - patched["gold_log_probability"]
        ),
        "baseline_minus_patched_gold_vs_competitor_margin": float(
            baseline["gold_vs_competitor_logit_margin"] - patched["gold_vs_competitor_logit_margin"]
        ),
        "patched_minus_baseline_gold_vocabulary_rank": float(
            patched["gold_vocabulary_rank"] - baseline["gold_vocabulary_rank"]
        ),
    }


def summarize(rows: list[dict[str, Any]], variants: list[str], seed: int, resamples: int) -> Any:
    summary = []
    metrics = (
        "baseline_minus_patched_gold_log_probability",
        "baseline_minus_patched_gold_vs_competitor_margin",
        "patched_minus_baseline_gold_vocabulary_rank",
    )
    for offset, variant in enumerate(variants):
        selected = [row["interventions"][variant]["causal_delta"] for row in rows]
        summary.append(
            {
                "variant": variant,
                **{
                    metric: bootstrap(
                        [float(value[metric]) for value in selected],
                        resamples=resamples,
                        seed=seed + offset * 101 + metric_index,
                    )
                    for metric_index, metric in enumerate(metrics)
                },
            }
        )
    return summary


def main() -> None:
    args = parse_args()
    if args.bootstrap_resamples <= 0:
        raise ValueError("bootstrap-resamples must be positive")
    checkpoint = args.checkpoint.expanduser().resolve()
    eval_set = args.eval_set_dir.expanduser().resolve()
    target_manifest = args.target_manifest.expanduser().resolve()
    manifest_path = eval_set / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]
    if len(samples) != 12:
        raise ValueError(f"causal audit requires the fixed 12-image set, got {len(samples)}")
    expected_keys = {str(sample["key"]) for sample in samples}
    target_words, target_payload = visual_targets(target_manifest, expected_keys)

    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    model.eval()
    modules = reader_modules(model)
    if any(layer > len(modules) for layer in args.layers):
        raise ValueError(f"selected layer exceeds model depth {len(modules)}")
    variants = [f"layer_{layer:02d}" for layer in args.layers] + ["all_layers"]
    rows = []
    try:
        for sample_index, sample in enumerate(samples):
            reference = str(sample["reference"])
            input_ids, labels, data_args = reference_inputs(model, processor, reference)
            with Image.open(eval_set / sample["image"]) as source:
                image = source.convert("RGB")
            gray = Image.new("RGB", image.size, color=(127, 127, 127))
            correct_batch = prepare_batch(model, processor, image, input_ids, labels, data_args)
            gray_batch = prepare_batch(model, processor, gray, input_ids, labels, data_args)
            if (
                correct_batch.inputs_embeds.shape != gray_batch.inputs_embeds.shape
                or not torch.equal(correct_batch.labels, gray_batch.labels)
                or not torch.equal(correct_batch.image_block_ids, gray_batch.image_block_ids)
            ):
                raise RuntimeError("real/gray batches do not have identical splice geometry")
            target, position, gold_id, ledger = target_position(
                model,
                processor,
                reference,
                correct_batch,
                target_words[str(sample["key"])],
            )
            gray_hidden, gray_outputs = run_and_capture(model, gray_batch, modules)
            correct_hidden, correct_outputs = run_and_capture(model, correct_batch, modules)
            baseline, competitor_id = token_scores(model, correct_hidden, position, gold_id)
            gray_scores, _ = token_scores(model, gray_hidden, position, gold_id, competitor_id)
            intervention_rows = {}
            for variant in variants:
                layers = (
                    tuple(range(1, len(modules) + 1))
                    if variant == "all_layers"
                    else (int(variant.removeprefix("layer_")),)
                )
                patched_hidden = run_with_patch(
                    model,
                    correct_batch,
                    modules,
                    gray_outputs,
                    position,
                    layers,
                )
                patched, _ = token_scores(model, patched_hidden, position, gold_id, competitor_id)
                intervention_rows[variant] = {
                    "layers": list(layers),
                    "patched": patched,
                    "causal_delta": causal_delta(baseline, patched),
                }

            reader_content = []
            direction = (
                (
                    model.lm_head.weight[int(gold_id.item())]
                    - model.lm_head.weight[int(competitor_id.item())]
                )
                .detach()
                .float()
            )
            for depth, (correct_output, gray_output) in enumerate(
                zip(correct_outputs, gray_outputs, strict=True), 1
            ):
                delta = (
                    correct_output[0, position].float() - gray_output[0, position].float()
                ).squeeze(0)
                reader_content.append(
                    {
                        "layer": depth,
                        "real_minus_gray_rms": float(delta.square().mean().sqrt()),
                        "gold_vs_competitor_direct_logit_alignment": float(delta @ direction),
                    }
                )

            row = {
                "sample_key": sample["key"],
                "image": sample["image"],
                "word": target["word"],
                "token_id": int(gold_id.item()),
                "predictor_position": int(position.item()),
                "competitor_token_id": int(competitor_id.item()),
                "competitor_token": processor.tokenizer.decode([int(competitor_id.item())]),
                "baseline": baseline,
                "full_gray_image": gray_scores,
                "selection_ledger": ledger,
                "reader_content": reader_content,
                "interventions": intervention_rows,
            }
            rows.append(row)
            print(
                f"[{sample_index + 1:02d}/{len(samples):02d}] {sample['key']} "
                f"word={target['word']} competitor={row['competitor_token']!r} "
                f"margin={baseline['gold_vs_competitor_logit_margin']:+.4f} "
                f"all-layer-effect={intervention_rows['all_layers']['causal_delta']['baseline_minus_patched_gold_vs_competitor_margin']:+.4f}",
                flush=True,
            )

        payload = {
            "schema_version": 1,
            "audit": "normalized Conditional Reader real-vs-gray output causal localization",
            "read_only": True,
            "checkpoint": checkpoint_provenance(checkpoint),
            "model_info": model_info,
            "data_provenance": {
                "manifest_path": str(manifest_path),
                "manifest_sha256": sha256(manifest_path),
                "target_manifest_path": str(target_manifest),
                "target_manifest_sha256": sha256(target_manifest),
                "target_manifest_provenance": target_payload.get("provenance"),
                "sample_keys": [sample["key"] for sample in samples],
            },
            "protocol": {
                "selected_layers": list(args.layers),
                "joint_intervention": "all 28 layers",
                "target_policy": "one manually verified visual word per image, strict one-token filter",
                "query_policy": "the teacher-forced text row immediately before the target token",
                "null": "RGB(127,127,127) image with source dimensions and identical caption prefix",
                "intervention": "replace only conditional_image_o_proj output at the target query; single selected layer or all layers",
                "competitor": "strongest non-gold vocabulary token under the unmodified real-image model",
                "positive_effect": "baseline-minus-patched > 0 means real-image reader content supported the correct word",
                "scope": "fixed 12-image functionality set; causal diagnostic, not population estimate or training objective",
            },
            "summary": summarize(
                rows,
                variants,
                seed=args.bootstrap_seed,
                resamples=args.bootstrap_resamples,
            ),
            "rows": rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(payload["summary"], indent=2), flush=True)
        print(f"output={args.output}", flush=True)
    finally:
        del modules, model, processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
