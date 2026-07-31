"""Offline checkpoint + sealed-panel Visual-Next evaluator.

The CLI never downloads: Hugging Face offline flags are forced before loading.
It emits nothing unless every requested panel ID succeeds.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tarfile
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from PIL import Image

from devtools.breen_probe_common import discrimination_metrics
from devtools.visual_next_eval import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    CONDITIONS,
    RESULT_SCHEMA,
    atomic_write_result,
    caption_degeneration,
    checkpoint_representation_hook,
    gap_estimands,
    nce_controls,
    nextlat_rollout_raw,
    processed_patch_conditions,
    qa_estimands,
    representation_metrics,
    representation_summary,
    sha256_json,
    summarize_rollouts,
)
from devtools.visual_next_panel import file_sha256, validate_panel


class ProbeBackend(Protocol):
    metadata: dict[str, Any]
    processor_fingerprint: dict[str, Any]

    def preprocess(self, image: str) -> tuple[torch.Tensor, torch.Tensor]: ...
    def evaluate(
        self,
        example: dict[str, Any],
        conditions: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, Any]: ...


def _checkpoint_manifest(path: Path) -> list[dict[str, str | int]]:
    required = {
        "config.json",
        "trainer_state.json",
        "tokenizer_config.json",
        "generation_config.json",
        "visual_next_run_metadata.json",
    }
    files = {path / name for name in required}
    processor = [path / name for name in ("processor_config.json", "preprocessor_config.json")]
    if not any(item.is_file() for item in processor):
        raise FileNotFoundError("checkpoint requires processor/preprocessor config")
    files.update(item for item in processor if item.is_file())
    tokenizer_content = [
        path / name
        for name in (
            "tokenizer.json",
            "tokenizer.model",
            "vocab.json",
            "spiece.model",
            "sentencepiece.bpe.model",
        )
    ]
    if not any(item.is_file() for item in tokenizer_content):
        raise FileNotFoundError("checkpoint requires tokenizer model/vocab content")
    files.update(item for item in tokenizer_content if item.is_file())
    for pattern in ("merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template*"):
        files.update(path.glob(pattern))
    weight_index = path / "model.safetensors.index.json"
    if weight_index.is_file():
        files.add(weight_index)
        weight_map = json.loads(weight_index.read_text()).get("weight_map", {})
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("safetensors weight index has no weight_map")
        for relative in set(weight_map.values()):
            candidate = (path / str(relative)).resolve()
            if path.resolve() not in candidate.parents:
                raise ValueError("weight index path escapes checkpoint")
            files.add(candidate)
    else:
        weights = set(path.glob("*.safetensors"))
        if not weights:
            raise FileNotFoundError("checkpoint requires safetensors weights or index")
        files.update(weights)
    missing = sorted(file.name for file in files if not file.is_file())
    if missing:
        raise FileNotFoundError(f"checkpoint inference artifacts missing: {missing}")
    return [
        {
            "path": str(file.relative_to(path)),
            "size_bytes": file.stat().st_size,
            "sha256": file_sha256(file),
        }
        for file in sorted(files, key=lambda item: str(item.relative_to(path)))
    ]


def _checkpoint_hash(path: Path) -> tuple[str, list[dict[str, str | int]]]:
    manifest = _checkpoint_manifest(path)
    return sha256_json(manifest), manifest


def _run_metadata(path: Path, checkpoint: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if set(value) != {"campaign", "arm", "stage", "seed"}:
        raise ValueError("run metadata requires exactly campaign/arm/stage/seed")
    if not all(str(value[key]).strip() for key in ("campaign", "arm", "stage")):
        raise ValueError("campaign/arm/stage metadata must be non-empty")
    if not isinstance(value["seed"], int):
        raise ValueError("run metadata seed must be an integer")
    checkpoint_metadata = checkpoint / "visual_next_run_metadata.json"
    if file_sha256(path) != file_sha256(checkpoint_metadata):
        raise ValueError("run metadata differs from checkpoint-sealed launch metadata")
    trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
    config = json.loads((checkpoint / "config.json").read_text())
    for source in (trainer_state, config):
        for field in ("campaign", "arm", "stage", "seed"):
            if field in source and source[field] != value[field]:
                raise ValueError(f"sealed run metadata {field} disagrees with checkpoint evidence")
    step_match = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name)
    if step_match is None or trainer_state.get("global_step") != int(step_match.group(1)):
        raise ValueError("checkpoint step and trainer_state global_step do not agree")
    return {
        **value,
        "step": int(step_match.group(1)),
        "run_metadata_sha256": file_sha256(path),
    }


def _verify_offtree_teacher(model: Any) -> None:
    teacher_box = getattr(model, "_distill_teacher", None)
    if (
        not isinstance(teacher_box, list)
        or len(teacher_box) != 1
        or any(parameter.requires_grad for parameter in teacher_box[0].parameters())
        or any(module is teacher_box[0] for _, module in model.named_modules())
    ):
        raise ValueError("CLIP observation teacher must be frozen and off-tree")


def _select_auxiliary_hidden(
    final_hidden: torch.Tensor,
    captured_layer: torch.Tensor | None,
    auxiliary_layer: int | None,
    final_norm: torch.nn.Module,
) -> torch.Tensor:
    if auxiliary_layer is None:
        return final_hidden
    if captured_layer is None:
        raise ValueError(f"visual_aux_layer {auxiliary_layer} hook captured nothing")
    return final_norm(captured_layer)


class SmallVLMBackend:
    def __init__(self, checkpoint: Path, run_metadata: Path) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from vlm.inference.eval import load_model

        self.model, self.processor, _ = load_model(str(checkpoint), device="cuda")
        self.model.eval()
        self.checkpoint = checkpoint
        config = self.model.config
        self.objective = str(getattr(config, "visual_aux_objective", "none"))
        self.observation = str(getattr(config, "visual_aux_observation", "native"))
        if self.objective not in {"next_nce", "nextlat"}:
            raise ValueError("checkpoint is not a Visual-Next next_nce/nextlat checkpoint")
        if getattr(self.model, "visual_aux_head", None) is None:
            raise ValueError("checkpoint has no visual_aux_head")
        if self.observation == "clip":
            from vlm.vlm import attach_distill_teacher

            attach_distill_teacher(self.model)
            _verify_offtree_teacher(self.model)
        image_processor_state = (
            self.processor.image_processor.to_dict()
            if hasattr(self.processor.image_processor, "to_dict")
            else vars(self.processor.image_processor)
        )
        preprocessing_source = Path(__file__).parents[1] / "src/vlm/models/image_processing_raw.py"
        checkpoint_sha256, checkpoint_manifest = _checkpoint_hash(checkpoint)
        tokenizer_artifacts = [
            artifact
            for artifact in checkpoint_manifest
            if any(
                token in str(artifact["path"])
                for token in ("tokenizer", "vocab", "merges", "special_tokens", "added_tokens")
            )
        ]
        processor_state = {
            "processor_class": (
                f"{type(self.processor).__module__}.{type(self.processor).__qualname__}"
            ),
            "image_processor_class": (
                f"{type(self.processor.image_processor).__module__}."
                f"{type(self.processor.image_processor).__qualname__}"
            ),
            "image_processor_state": image_processor_state,
            "tokenizer_class": (
                f"{type(self.processor.tokenizer).__module__}."
                f"{type(self.processor.tokenizer).__qualname__}"
            ),
            "tokenizer_vocab_size": len(self.processor.tokenizer),
            "tokenizer_special_tokens_map": self.processor.tokenizer.special_tokens_map,
            "tokenizer_added_vocab": self.processor.tokenizer.get_added_vocab(),
            "tokenizer_artifacts": tokenizer_artifacts,
            "preprocessing_code_sha256": file_sha256(preprocessing_source),
        }
        self.processor_fingerprint = {**processor_state, "sha256": sha256_json(processor_state)}
        sealed_metadata = _run_metadata(run_metadata, checkpoint)
        self.metadata = {
            **sealed_metadata,
            "objective": self.objective,
            "observation": self.observation,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_manifest": checkpoint_manifest,
        }

    def preprocess(self, image: str) -> tuple[torch.Tensor, torch.Tensor]:
        from PIL import Image

        with Image.open(image) as raw:
            output = self.processor.image_processor.preprocess([raw.convert("RGB")])
        device = self.model.device
        dtype = next(self.model.parameters()).dtype
        return output["pixel_values"][0].to(device, dtype), output["image_position_ids"][0].to(
            device
        )

    def _sequence_nll(
        self,
        target_text: str,
        patches: torch.Tensor,
        positions: torch.Tensor,
        *,
        prefix: str = "",
    ) -> tuple[float, int]:
        image_token = int(self.model.config.image_token_index)
        prefix_ids = self.processor.tokenizer(prefix, add_special_tokens=False).input_ids
        target_ids = self.processor.tokenizer(target_text, add_special_tokens=False).input_ids
        sequence = torch.tensor([[image_token, *prefix_ids, *target_ids]], device=self.model.device)
        ignore_index = int(getattr(self.model.config, "ignore_index", -100))
        labels = torch.full_like(sequence, ignore_index)
        labels[:, 1 + len(prefix_ids) :] = sequence[:, 1 + len(prefix_ids) :]
        captured: dict[str, torch.Tensor] = {}
        original = self.model.prepare_inputs_labels_for_multimodal

        def spy(*args: Any, **kwargs: Any):
            output = original(*args, **kwargs)
            captured["labels"] = output[5]
            return output

        self.model.prepare_inputs_labels_for_multimodal = spy
        try:
            with torch.no_grad():
                output = self.model(
                    input_ids=sequence,
                    attention_mask=torch.ones_like(sequence),
                    labels=labels,
                    images=[patches],
                    image_position_ids=[positions],
                    use_cache=False,
                )
        finally:
            self.model.prepare_inputs_labels_for_multimodal = original
        count = int((captured["labels"] != ignore_index).sum())
        if output.loss is None or count == 0 or count != len(target_ids):
            raise ValueError("teacher-forcing forward returned no caption loss/tokens")
        return float(output.loss.float()) * count, count

    def _representations(self, patches: torch.Tensor, positions: torch.Tensor) -> dict[str, Any]:
        from vlm.models.modeling_vlm import prepare_visual_aux_observations

        captured: dict[str, torch.Tensor] = {}
        original = self.model.prepare_inputs_labels_for_multimodal
        auxiliary_layer = getattr(self.model.config, "visual_aux_layer", None)
        layer_handle = None

        if auxiliary_layer is not None:

            def capture_layer(_module: Any, _args: Any, output: Any) -> None:
                captured["layer"] = output[0] if isinstance(output, tuple) else output

            layer_handle = self.model.model.layers[int(auxiliary_layer) - 1].register_forward_hook(
                capture_layer
            )

        def spy(*args: Any, **kwargs: Any):
            kwargs["with_image_block_ids"] = True
            output = original(*args, **kwargs)
            captured["block_ids"] = output[6]
            return output

        self.model.prepare_inputs_labels_for_multimodal = spy
        image_token = int(self.model.config.image_token_index)
        sequence = torch.tensor([[image_token, 13]], device=self.model.device)
        try:
            with torch.no_grad():
                output = self.model(
                    input_ids=sequence,
                    attention_mask=torch.ones_like(sequence),
                    images=[patches],
                    image_position_ids=[positions],
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            self.model.prepare_inputs_labels_for_multimodal = original
            if layer_handle is not None:
                layer_handle.remove()
        hidden_stream = _select_auxiliary_hidden(
            output.hidden_states[-1],
            captured.get("layer"),
            auxiliary_layer,
            self.model.model.norm,
        )
        hidden = hidden_stream[0][captured["block_ids"][0] >= 0]
        features = self.model.encode_raw_patches([patches], [positions])
        observations = prepare_visual_aux_observations(
            self.model,
            self.observation,
            features,
            [patches],
            [positions],
            self.model.device,
            hidden.dtype,
        )
        if len(observations) != 1 or not 2 <= hidden.shape[0] <= observations[0].shape[0]:
            raise ValueError("hidden/observation image rows are missing or misaligned")
        observations = observations[0][: hidden.shape[0]]
        current, next_observation = hidden[:-1], observations[1:]
        pre, post = checkpoint_representation_hook(
            self.model.visual_aux_head, self.objective, current, next_observation
        )
        target = observations[1:].float() if self.objective == "next_nce" else hidden[1:].float()
        return {
            "pre": pre,
            "post": post,
            "prediction": post,
            "target": target,
            "hidden": hidden,
            "observations": observations,
        }

    def evaluate(
        self,
        example: dict[str, Any],
        conditions: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, Any]:
        nll = {
            name: self._sequence_nll(example["caption"], patches, positions)
            for name, (patches, positions) in conditions.items()
        }
        qa: dict[str, list[bool]] = {condition: [] for condition in CONDITIONS}
        for condition, (patches, positions) in conditions.items():
            for item in example["qa"]:
                scores = []
                for choice in item["choices"]:
                    total, count = self._sequence_nll(
                        choice,
                        patches,
                        positions,
                        prefix=f"{item['question']}\nAnswer: ",
                    )
                    scores.append(total / count)
                qa[condition].append(int(torch.tensor(scores).argmin()) == item["answer_index"])
        representations = {
            condition: self._representations(*conditions[condition])
            for condition in ("true", "content_shuffle", "position_shuffle")
        }
        from vlm.inference.eval import generate_response

        caption = generate_response(
            self.model,
            self.processor,
            query="Describe the image precisely.",
            images=example["image"],
            temperature=0,
            do_sample=False,
            max_new_tokens=64,
        )
        objective = {}
        for condition, representation in representations.items():
            objective[condition] = (
                nce_controls(
                    representation["prediction"],
                    representation["observations"],
                    float(getattr(self.model.config, "visual_aux_temperature", 0.07)),
                )
                if self.objective == "next_nce"
                else nextlat_rollout_raw(
                    self.model.visual_aux_head,
                    representation["hidden"],
                    representation["observations"],
                )
            )
        return {
            "nll": nll,
            "qa": qa,
            "representations": representations,
            "objective": objective,
            "caption": caption,
        }


class CollapseBackend(SmallVLMBackend):
    """Load checkpoint representations without requiring a sealed eval panel."""

    def __init__(self, checkpoint: Path) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from vlm.inference.eval import load_model

        self.model, self.processor, _ = load_model(str(checkpoint), device="cuda")
        self.model.eval()
        self.checkpoint = checkpoint
        self.objective = str(getattr(self.model.config, "visual_aux_objective", "none"))
        self.observation = str(getattr(self.model.config, "visual_aux_observation", "native"))
        self.nextlat_delta = bool(getattr(self.model.config, "visual_aux_nextlat_delta", False))
        if self.objective != "nextlat":
            raise ValueError("collapse probe requires a NextLat checkpoint")
        if getattr(self.model, "visual_aux_head", None) is None:
            raise ValueError("checkpoint has no visual_aux_head")
        if self.observation == "clip":
            from vlm.vlm import attach_distill_teacher

            attach_distill_teacher(self.model)
            _verify_offtree_teacher(self.model)


def transition_controls(
    transition: torch.nn.Module,
    hidden: torch.Tensor,
    observations: torch.Tensor,
    *,
    nextlat_delta: bool = False,
    shuffled_observations: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compare NextLat with identity and shuffled/zero-observation counterfactuals."""
    if hidden.ndim != 2 or observations.ndim != 2 or hidden.shape[0] != observations.shape[0]:
        raise ValueError("hidden and observations must be aligned row matrices")
    if hidden.shape[0] < 3:
        raise ValueError("collapse controls require at least three image rows")
    current = hidden[:-1]
    next_hidden = hidden[1:].float()
    next_observation = observations[1:].to(current.device, current.dtype)
    shuffled_observation = (
        next_observation.roll(1, dims=0)
        if shuffled_observations is None
        else shuffled_observations[1:].to(current.device, current.dtype)
    )
    if shuffled_observation.shape != next_observation.shape:
        raise ValueError("shuffled observations must match the positive observation shape")
    step = transition.raw_delta if nextlat_delta else getattr(transition, "transition", transition)
    with torch.no_grad():
        prediction = step(current, next_observation).float()
        shuffled_prediction = step(current, shuffled_observation).float()
        zero_prediction = step(current, torch.zeros_like(next_observation)).float()
    identity = current.float()
    raw_target_delta = next_hidden - identity
    if nextlat_delta:
        target = raw_target_delta / raw_target_delta.square().mean(
            -1, keepdim=True
        ).sqrt().clamp_min(1e-6)
        baseline = torch.zeros_like(target)
    else:
        target = next_hidden
        baseline = identity

    def smooth(left: torch.Tensor) -> float:
        return float(F.smooth_l1_loss(left, target))

    baseline_error = smooth(baseline)
    true_error = smooth(prediction)
    target_delta = raw_target_delta.norm(dim=-1)
    result = {
        "pairs": float(current.shape[0]),
        "true_smooth_l1": true_error,
        "shuffled_smooth_l1": smooth(shuffled_prediction),
        "zero_smooth_l1": smooth(zero_prediction),
        "target_delta": float(target_delta.mean()),
        "target_relative_delta": float(
            (target_delta / identity.norm(dim=-1).clamp_min(1e-12)).mean()
        ),
        "predicted_delta": float(
            prediction.norm(dim=-1).mean()
            if nextlat_delta
            else (prediction - identity).norm(dim=-1).mean()
        ),
        "shuffle_observation_effect": float((prediction - shuffled_prediction).norm(dim=-1).mean()),
        "zero_observation_effect": float((prediction - zero_prediction).norm(dim=-1).mean()),
    }
    if nextlat_delta:
        result.update(
            {
                "zero_delta_smooth_l1": baseline_error,
                "normalized_delta_improvement": 1 - true_error / max(baseline_error, 1e-12),
                "true_target_cosine": float(F.cosine_similarity(prediction, target).mean()),
                "shuffled_target_cosine": float(
                    F.cosine_similarity(shuffled_prediction, target).mean()
                ),
                "zero_target_cosine": float(F.cosine_similarity(zero_prediction, target).mean()),
            }
        )
        result["true_shuffled_cosine_gap"] = (
            result["true_target_cosine"] - result["shuffled_target_cosine"]
        )
    else:
        result["identity_smooth_l1"] = baseline_error
        result["identity_normalized_improvement"] = 1 - true_error / max(baseline_error, 1e-12)
    return result


def _collapse_images(wds_root: Path, count: int) -> list[Image.Image]:
    shards = sorted(wds_root.glob("*.tar"))
    if len(shards) < count:
        raise ValueError(f"need {count} WDS shards, found {len(shards)}")
    selected = [shards[index * len(shards) // count] for index in range(count)]
    images = []
    for shard in selected:
        with tarfile.open(shard, "r:") as archive:
            member = next(item for item in archive if item.name.endswith(".img0.png"))
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"cannot read {member.name} from {shard}")
            with Image.open(io.BytesIO(stream.read())) as image:
                images.append(image.convert("RGB").copy())
    return images


def run_collapse_probe(checkpoint: Path, wds_root: Path, samples: int) -> dict[str, Any]:
    backend = CollapseBackend(checkpoint)
    representations = []
    for image in _collapse_images(wds_root, samples):
        output = backend.processor.image_processor.preprocess([image])
        device = backend.model.device
        dtype = next(backend.model.parameters()).dtype
        patches = output["pixel_values"][0].to(device, dtype)
        positions = output["image_position_ids"][0].to(device)
        with torch.no_grad():
            representations.append(backend._representations(patches, positions))

    controls, rollouts = [], []
    prediction_means, target_means, hidden_means = [], [], []
    shape_groups: dict[tuple[int, ...], list[int]] = {}
    for index, representation in enumerate(representations):
        shape_groups.setdefault(tuple(representation["observations"].shape), []).append(index)
    shuffled_images = {
        index: group[(offset + 1) % len(group)]
        for group in shape_groups.values()
        if len(group) >= 2
        for offset, index in enumerate(group)
    }
    for index, representation in enumerate(representations):
        hidden, observations = representation["hidden"], representation["observations"]
        if index in shuffled_images:
            controls.append(
                transition_controls(
                    backend.model.visual_aux_head,
                    hidden,
                    observations,
                    nextlat_delta=backend.nextlat_delta,
                    shuffled_observations=representations[shuffled_images[index]]["observations"],
                )
            )
        if backend.nextlat_delta:
            current = hidden[:-1]
            raw_target_delta = hidden[1:].float() - current.float()
            target = raw_target_delta / raw_target_delta.square().mean(
                -1, keepdim=True
            ).sqrt().clamp_min(1e-6)
            with torch.no_grad():
                prediction = backend.model.visual_aux_head.raw_delta(
                    current, observations[1:].to(current.device, current.dtype)
                ).float()
        else:
            rollouts.append(
                nextlat_rollout_raw(backend.model.visual_aux_head, hidden, observations)
            )
            prediction = representation["prediction"]
            target = representation["target"]
        prediction_means.append(prediction.mean(0).cpu())
        target_means.append(target.mean(0).cpu())
        hidden_means.append(hidden.float().mean(0).cpu())
    if not controls:
        raise ValueError("collapse probe found no shape-compatible cross-image controls")
    total_pairs = sum(row["pairs"] for row in controls)

    def weighted(key: str) -> float:
        return sum(row[key] * row["pairs"] for row in controls) / total_pairs

    predictions, targets = torch.stack(prediction_means), torch.stack(target_means)
    return {
        "schema": (
            "small-vlm.visual-next-collapse-probe/v2"
            if backend.nextlat_delta
            else "small-vlm.visual-next-collapse-probe/v1"
        ),
        "checkpoint": str(checkpoint.resolve()),
        "objective": backend.objective,
        "observation": backend.observation,
        "nextlat_delta": backend.nextlat_delta,
        "images": samples,
        "pairs": int(total_pairs),
        "controls": {key: weighted(key) for key in controls[0] if key != "pairs"},
        "rollouts": {} if backend.nextlat_delta else summarize_rollouts(rollouts),
        "representations": {
            "target_image_means": representation_summary(targets),
            "hidden_image_means": representation_summary(torch.stack(hidden_means)),
            "prediction_target_discrimination": discrimination_metrics(
                F.normalize(predictions, dim=-1), F.normalize(targets, dim=-1)
            ),
        },
    }


def collapse_main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(description="NextLat checkpoint collapse probe")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--wds-root", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.samples < 2:
        raise ValueError("samples must be at least two")
    result = run_collapse_probe(args.checkpoint, args.wds_root, args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


def _aggregate_nce(rows: list[dict[str, float]]) -> dict[str, float | int]:
    total = int(sum(row["n_pairs"] for row in rows))
    if total <= 0:
        raise ValueError("NCE aggregation has no valid pairs")

    def weighted(key: str) -> float:
        return sum(row[key] * row["n_pairs"] for row in rows) / total

    return {
        "n_pairs": total,
        "candidate_count_mean": weighted("candidate_count"),
        "random_top1_baseline": weighted("random_top1_baseline"),
        "next_nll": weighted("next_nll"),
        "identity_nll": weighted("identity_nll"),
        "reverse_nll": weighted("reverse_nll"),
        "next_top1": weighted("next_top1"),
        "identity_top1": weighted("identity_top1"),
        "reverse_top1": weighted("reverse_top1"),
        "next_margin": weighted("next_margin"),
    }


def _corruption_comparison(conditions: dict[str, dict[str, Any]], key: str) -> dict[str, float]:
    content = float(conditions["content_shuffle"][key]) - float(conditions["true"][key])
    position = float(conditions["position_shuffle"][key]) - float(conditions["true"][key])
    return {
        "content_shuffle_gap": content,
        "position_shuffle_gap": position,
        "content_minus_position_gap": content - position,
        "content_to_position_gap_ratio": content / max(abs(position), 1e-12),
    }


def run_probe(
    panel_path: Path,
    checkpoint: Path,
    split: str,
    output: Path,
    scorer: str,
    *,
    backend: ProbeBackend | None = None,
    run_metadata: Path | None = None,
) -> dict[str, Any]:
    if scorer != "none":
        raise ValueError("semantic scoring is fail-closed until a sealed scorer is implemented")
    panel = json.loads(panel_path.read_text())
    validate_panel(panel, verify_images=True)
    selected = [example for example in panel["examples"] if split in example["splits"]]
    expected = 64 if split == "quick-64" else 256
    if len(selected) != expected:
        raise ValueError("panel split membership is incomplete")
    if backend is None and run_metadata is None:
        raise ValueError("real checkpoint probes require sealed --run-metadata")
    backend = backend or SmallVLMBackend(checkpoint, run_metadata)  # type: ignore[arg-type]
    if panel.get("campaign") != "visual-next-4m" or backend.metadata.get("campaign") != panel.get(
        "campaign"
    ):
        raise ValueError("backend campaign does not match sealed panel campaign")
    by_id = {example["id"]: example for example in panel["examples"]}
    records, failures = [], []
    for example in selected:
        try:
            patches, positions = backend.preprocess(example["image"])
            donor_patches, donor_positions = backend.preprocess(by_id[example["donor_id"]]["image"])
            conditions = processed_patch_conditions(
                patches,
                positions,
                donor_patches,
                donor_positions,
                content_seed=example["control_seeds"]["content_shuffle"],
                position_seed=example["control_seeds"]["position_shuffle"],
            )
            records.append((example["id"], backend.evaluate(example, conditions)))
        except Exception as error:  # noqa: BLE001 - formal run records then fails closed
            failures.append({"id": example["id"], "error": f"{type(error).__name__}: {error}"})
    if failures or len(records) != expected:
        raise RuntimeError(
            f"formal probe incomplete ({len(records)}/{expected}); failures={failures[:3]}"
        )
    representation_summary = {}
    for condition in ("true", "content_shuffle", "position_shuffle"):
        predictions = torch.stack(
            [record[1]["representations"][condition]["prediction"].mean(0) for record in records]
        )
        targets = torch.stack(
            [record[1]["representations"][condition]["target"].mean(0) for record in records]
        )
        pre = torch.stack(
            [record[1]["representations"][condition]["pre"].mean(0) for record in records]
        )
        post = torch.stack(
            [record[1]["representations"][condition]["post"].mean(0) for record in records]
        )
        representation_summary[condition] = representation_metrics(predictions, targets, pre, post)
    objective = backend.metadata["objective"]
    objective_conditions = {}
    for condition in ("true", "content_shuffle", "position_shuffle"):
        objective_conditions[condition] = (
            _aggregate_nce([record[1]["objective"][condition] for record in records])
            if objective == "next_nce"
            else summarize_rollouts([record[1]["objective"][condition] for record in records])
        )
    comparison_key = "next_nll" if objective == "next_nce" else "1"
    comparison_conditions = (
        objective_conditions
        if objective == "next_nce"
        else {
            condition: metrics[comparison_key]
            for condition, metrics in objective_conditions.items()
        }
    )
    objective_metrics = {
        "conditions": objective_conditions,
        "corruption": _corruption_comparison(
            comparison_conditions,
            "next_nll" if objective == "next_nce" else "identity_normalized_improvement",
        ),
    }
    result = {
        "schema": RESULT_SCHEMA,
        "provenance": backend.metadata,
        "split": split,
        "panel_sha256": file_sha256(panel_path),
        "processor_fingerprint": backend.processor_fingerprint,
        "estimator": {"bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_samples": BOOTSTRAP_SAMPLES},
        "semantic_scorer": None,
        "successful_ids": [identifier for identifier, _ in records],
        "counts": {"requested": expected, "succeeded": len(records), "skipped": 0, "failures": []},
        "metrics": {
            "caption_nll_gaps": gap_estimands([record[1]["nll"] for record in records]),
            "qa": qa_estimands([record[1]["qa"] for record in records]),
            "representations": {
                "conditions": representation_summary,
                "corruption": _corruption_comparison(
                    {
                        condition: summary["post"]
                        for condition, summary in representation_summary.items()
                    },
                    "effective_rank",
                ),
            },
            "objective": objective_metrics,
            "caption_degeneration": caption_degeneration(
                [record[1]["caption"] for record in records]
            ),
        },
    }
    atomic_write_result(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("quick-64", "full-256"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scorer", default="none")
    parser.add_argument("--run-metadata", type=Path, required=True)
    args = parser.parse_args()
    run_probe(
        args.panel,
        args.checkpoint,
        args.split,
        args.output,
        args.scorer,
        run_metadata=args.run_metadata,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "collapse":
        collapse_main(sys.argv[2:])
    else:
        main()
