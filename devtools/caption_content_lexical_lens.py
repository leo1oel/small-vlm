"""Read-only layerwise tied-LM-head audit on the fixed caption functionality set.

Targets are deterministic, single-token alphabetic content words.  This is a
lexical audit, not a claim that every selected noun/adjective is visually
grounded; the output records every candidate and exclusion.  Run one native,
one external, and one strict-native 12-image-overfit checkpoint together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib

CONDITIONS = ("correct", "shuffled", "blank")
STOPWORDS = frozenset(
    "a an and are as at be been being by for from has have in into is it its of on or "
    "that the their there these this those to was were with".split()
)
WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)?")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap(values: list[float], n: int, seed: int) -> dict[str, float | int | None]:
    array = np.asarray([x for x in values if math.isfinite(x)], dtype=np.float64)
    if not array.size:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, array.size, (n, array.size))].mean(1)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def select_targets(
    reference: str,
    tokenizer: Any,
    allowed_words: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select strict one-token words and return an auditable exclusion ledger."""
    encoded = tokenizer(reference, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    offsets = [tuple(x) for x in encoded["offset_mapping"]]
    selected, ledger = [], []
    selected_words: set[str] = set()
    for match in WORD_RE.finditer(reference):
        word = match.group(0)
        normalized_word = word.lower()
        covering = [
            i for i, (lo, hi) in enumerate(offsets) if hi > match.start() and lo < match.end()
        ]
        reason = None
        if normalized_word not in allowed_words:
            reason = "not_in_manually_verified_visual_target_manifest"
        elif normalized_word in selected_words:
            reason = "repeated_visual_target_occurrence"
        elif normalized_word in STOPWORDS:
            reason = "closed_class_stopword"
        elif len(covering) != 1:
            reason = "not_exactly_one_token"
        else:
            lo, hi = offsets[covering[0]]
            decoded_span = reference[lo:hi].strip()
            if lo > match.start() or hi < match.end() or decoded_span != word:
                reason = "token_does_not_exactly_cover_word_after_whitespace_strip"
        row = {
            "word": word,
            "character_span": list(match.span()),
            "token_indices": covering,
            "token_ids": [int(ids[i]) for i in covering],
            "excluded_reason": reason,
        }
        ledger.append(row)
        if reason is None:
            selected.append({**row, "reference_token_index": covering[0]})
            selected_words.add(normalized_word)
    return selected, ledger


def tied_head_contract(model: Any) -> dict[str, Any]:
    head, embed = model.lm_head.weight, model.model.embed_tokens.weight
    same_object = head is embed
    same_pointer = head.untyped_storage().data_ptr() == embed.untyped_storage().data_ptr()
    exact = head.shape == embed.shape and bool(torch.equal(head.detach(), embed.detach()))
    report = {
        "same_parameter_object": same_object,
        "same_storage_data_ptr": same_pointer,
        "exact_values": exact,
        "shape": list(head.shape),
    }
    if not (same_object or same_pointer):
        raise RuntimeError(f"checkpoint violates tied lm_head/embed contract: {report}")
    return report


def capture_layers(
    model: Any, batch: PreparedBackboneBatch, positions: torch.Tensor
) -> list[torch.Tensor]:
    states: dict[int, torch.Tensor] = {}
    handles = []
    for depth, layer in enumerate(model.model.layers, 1):

        def hook(_module: Any, _args: Any, output: Any, depth: int = depth) -> None:
            value = output[0] if isinstance(output, tuple) else output
            states[depth] = value[0, positions].detach()

        handles.append(layer.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            run_backbone(model, batch)
    finally:
        for handle in handles:
            handle.remove()
    if len(states) != len(model.model.layers):
        raise RuntimeError("failed to capture every decoder layer")
    return [states[i] for i in range(1, len(states) + 1)]


def checkpoint_provenance(path: Path) -> dict[str, Any]:
    files = sorted(
        p for p in path.iterdir() if p.name == "config.json" or p.suffix == ".safetensors"
    )
    if not files or not (path / "config.json").is_file():
        raise FileNotFoundError(f"checkpoint lacks config/weights: {path}")
    return {
        "path": str(path.resolve()),
        "files": [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files],
    }


def evaluate(
    label: str,
    checkpoint: Path,
    samples: list[dict[str, Any]],
    images: list[Image.Image],
    visual_targets: dict[str, set[str]],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    model, processor, info = load_model(str(checkpoint), bf16=True)
    if str(getattr(model.config, "conversation_version", "")) != "plain":
        raise ValueError(f"{label}: expected plain caption checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model.eval()
    tie = tied_head_contract(model)
    rows: list[dict[str, Any]] = []
    selection_rows = []
    for sample_index, sample in enumerate(samples):
        reference = str(sample["reference"])
        allowed_words = visual_targets.get(str(sample["key"]), set())
        if not allowed_words:
            raise ValueError(f"{sample['key']}: visual-target manifest has no words")
        targets, ledger = select_targets(reference, processor.tokenizer, allowed_words)
        if not targets:
            raise ValueError(
                f"{sample['key']}: no manually verified visual target is one tokenizer token"
            )
        input_ids, labels, data_args = reference_inputs(model, processor, reference)
        ignore = int(getattr(model.config, "ignore_index", -100))
        shifted = torch.nn.functional.pad(labels, (0, 1), value=ignore)[..., 1:]
        valid_positions = (shifted[0].ne(ignore)).nonzero(as_tuple=True)[0]
        supervised = shifted[0, valid_positions].tolist()
        ref_ids = processor.tokenizer(reference, add_special_tokens=False)["input_ids"]
        terminal = str(getattr(model.config, "plain_caption_terminal", "newline"))
        if terminal == "eos":
            expected_supervised = [*ref_ids, int(processor.tokenizer.eos_token_id)]
            terminal_matches = supervised == expected_supervised
        else:
            # Legacy plain captions append a newline before tokenization, so
            # final punctuation can merge with it. Preserve the old strict
            # length check and verify selected visual targets directly.
            terminal_matches = len(supervised) == len(ref_ids)
        if not terminal_matches or any(
            supervised[target["reference_token_index"]] != target["token_ids"][0]
            for target in targets
        ):
            raise RuntimeError(
                f"{sample['key']}: selected targets do not align with teacher-forced labels"
            )
        target_ids = torch.tensor([t["token_ids"][0] for t in targets], device=model.device)
        condition_images = {
            "correct": images[sample_index],
            "shuffled": images[(sample_index + 1) % len(images)],
            "blank": Image.new("RGB", images[sample_index].size, (127, 127, 127)),
        }
        scores: dict[str, list[dict[str, float | int]]] = {}
        for condition, image in condition_images.items():
            media = prepare_media_inputs(model, processor, [image], [], data_args)
            batch = prepare_backbone_batch(
                model, input_ids, torch.ones_like(input_ids), labels, media
            )
            if batch.labels is None:
                raise RuntimeError("multimodal splice dropped teacher-forced labels")
            batch_shifted = torch.nn.functional.pad(batch.labels, (0, 1), value=ignore)[..., 1:]
            batch_valid_positions = (batch_shifted[0].ne(ignore)).nonzero(as_tuple=True)[0]
            positions = torch.stack(
                [batch_valid_positions[t["reference_token_index"]] for t in targets]
            )
            layers = capture_layers(model, batch, positions)
            layer_scores = []
            with torch.inference_mode():
                for hidden in layers:
                    logits = model.lm_head(model.model.norm(hidden)).float()
                    gold = logits.gather(1, target_ids[:, None]).squeeze(1)
                    logp = gold - torch.logsumexp(logits, dim=1)
                    rank = logits.gt(gold[:, None]).sum(1) + 1
                    layer_scores.append(
                        {
                            "word_log_probability": logp.cpu().tolist(),
                            "first_token_vocabulary_rank": rank.cpu().tolist(),
                        }
                    )
            scores[condition] = layer_scores
        donor = samples[(sample_index + 1) % len(samples)]["key"]
        for target_index, target in enumerate(targets):
            for depth in range(len(model.model.layers)):
                correct = scores["correct"][depth]
                row = {
                    "sample_key": sample["key"],
                    "image": sample["image"],
                    "shuffled_donor_key": donor,
                    "word": target["word"],
                    "character_span": target["character_span"],
                    "token_id": target["token_ids"][0],
                    "layer": depth + 1,
                }
                for control in ("shuffled", "blank"):
                    other = scores[control][depth]
                    row[f"correct_minus_{control}_word_logprob"] = (
                        correct["word_log_probability"][target_index]
                        - other["word_log_probability"][target_index]
                    )
                    row[f"correct_minus_{control}_first_token_rank"] = (
                        correct["first_token_vocabulary_rank"][target_index]
                        - other["first_token_vocabulary_rank"][target_index]
                    )
                rows.append(row)
        selection_rows.append(
            {
                "sample_key": sample["key"],
                "reference": reference,
                "allowed_visual_words": sorted(allowed_words),
                "selected_count": len(targets),
                "candidate_ledger": ledger,
            }
        )
    aggregate = []
    for depth in range(1, len(model.model.layers) + 1):
        subset = [r for r in rows if r["layer"] == depth]
        item: dict[str, Any] = {"layer": depth}
        for control in ("shuffled", "blank"):
            for metric in ("word_logprob", "first_token_rank"):
                key = f"correct_minus_{control}_{metric}"
                item[key] = bootstrap([float(r[key]) for r in subset], resamples, seed + depth)
        aggregate.append(item)
    del model, processor
    torch.cuda.empty_cache()
    return {
        "label": label,
        "checkpoint": checkpoint_provenance(checkpoint),
        "model_info": info,
        "tied_weight_audit": tie,
        "content_target_selection": selection_rows,
        "per_image_word_layer_rows": rows,
        "layerwise_pair_bootstrap": aggregate,
    }


def parse_model(value: str) -> tuple[str, Path]:
    label, separator, raw = value.partition("=")
    path = Path(raw).expanduser().resolve()
    if not separator or not label or not path.is_dir():
        raise argparse.ArgumentTypeError("model must be LABEL=/existing/checkpoint")
    return label, path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=parse_model, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    args = parser.parse_args()
    if len(args.model) != 3 or len(dict(args.model)) != 3:
        raise ValueError("pass exactly three uniquely labeled native/external/strict-native models")
    manifest_path = args.eval_set_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]
    if len(samples) != 12:
        raise ValueError(f"audit A requires exactly 12 functionality samples, got {len(samples)}")
    target_payload = json.loads(args.target_manifest.read_text())
    visual_targets = {
        str(row["key"]): {
            str(word).lower()
            for region in row.get("regions", [])
            for word in region.get("target_words", [])
        }
        for row in target_payload.get("samples", [])
    }
    expected_keys = {str(sample["key"]) for sample in samples}
    if set(visual_targets) != expected_keys:
        raise ValueError(
            "target manifest sample keys do not exactly match the functionality set: "
            f"missing={sorted(expected_keys - set(visual_targets))}, "
            f"extra={sorted(set(visual_targets) - expected_keys)}"
        )
    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as image:
            images.append(image.convert("RGB"))
    payload: dict[str, Any] = {
        "schema_version": 1,
        "audit": "A: layerwise tied-LM-head content-word lexical lens",
        "read_only": True,
        "data_provenance": {
            "manifest_path": str(manifest_path.resolve()),
            "manifest_sha256": sha256(manifest_path),
            "target_manifest_path": str(args.target_manifest.resolve()),
            "target_manifest_sha256": sha256(args.target_manifest),
            "target_manifest_provenance": target_payload.get("provenance"),
            "dataset": manifest.get("dataset"),
            "selection_kind": manifest.get("selection_kind"),
            "sample_keys": [s["key"] for s in samples],
            "image_sha256": {s["key"]: sha256(args.eval_set_dir / s["image"]) for s in samples},
        },
        "protocol": {
            "conditions": list(CONDITIONS),
            "shuffle": "cyclic next image in manifest order",
            "blank": "RGB(127,127,127), source dimensions",
            "teacher_forcing": "full reference",
            "lens": "each decoder-layer output -> checkpoint final RMSNorm -> checkpoint tied LM head",
            "target_policy": "manual visual-target manifest, then strict one-token filter with whitespace-only token-boundary tolerance",
            "grounding_disclaimer": "manually verified primary-region words on a fixed 12-image diagnostic set; not a population estimate",
            "word_log_probability": "teacher-forced sum of subtoken log probabilities (one term under strict policy)",
            "rank_metric": "first-token vocabulary rank (one-based; lower is better)",
            "bootstrap_unit": "image-word pair; percentile 95% CI; fixed set only",
        },
        "kill_criteria": {
            "tie_contract": "kill immediately if lm_head and embed_tokens do not share storage",
            "lexical_mediation": "kill the checkpoint as unsupported if final-layer correct-minus-shuffled and correct-minus-blank word-logprob CI upper bounds are <= 0",
            "rank_corroboration": "support requires negative correct-minus-control rank deltas; rank is secondary to log probability",
            "scope": "fixed 12-image overfit functionality set; no population or run-to-run inference",
        },
        "models": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for label, checkpoint in args.model:
        payload["models"].append(
            evaluate(
                label,
                checkpoint,
                samples,
                images,
                visual_targets,
                args.bootstrap_resamples,
                args.bootstrap_seed,
            )
        )
        args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
