"""Source-pixel occlusion and native reader-output replacement for fixed facts."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from attention_bridge_common import prepare_backbone_batch
from caption_conditional_reader_causal_audit import reader_modules, run_and_capture, run_with_patch
from caption_fact_choice import score
from caption_gradient_geometry import reference_inputs
from caption_region_causal_audit import bbox_mask
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


def image_conditions(image, bbox):
    pixels = np.asarray(image)
    mask = bbox_mask(image.size, bbox)

    def erase(selected):
        return Image.fromarray(np.where(selected[..., None], 128, pixels).astype(np.uint8))

    conditions = {
        "intact": image,
        "region_removed": erase(mask),
        "region_only": erase(~mask),
        "blank": Image.new("RGB", image.size, (128, 128, 128)),
    }
    w, h = image.size
    for y in range(3):
        for x in range(3):
            tile = np.zeros((h, w), dtype=bool)
            tile[y * h // 3 : (y + 1) * h // 3, x * w // 3 : (x + 1) * w // 3] = True
            conditions[f"remove_tile_{y}_{x}"] = erase(tile)
    return conditions


@torch.inference_mode()
def reader_effects(model, processor, conditions, prefix, candidate):
    ids, labels, data_args = reference_inputs(model, processor, prefix + candidate)
    prefix_ids = processor.tokenizer(prefix, add_special_tokens=False)["input_ids"]
    text_ids = processor.tokenizer(prefix + candidate, add_special_tokens=False)["input_ids"]
    if text_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("unstable prefix tokenization")
    batches = {}
    for name in ("intact", "region_removed", "blank"):
        media = prepare_media_inputs(model, processor, [conditions[name]], [], data_args)
        batches[name] = prepare_backbone_batch(model, ids, torch.ones_like(ids), labels, media)
    baseline = batches["intact"]
    for batch in batches.values():
        assert torch.equal(batch.labels, baseline.labels)
        assert torch.equal(batch.image_block_ids, baseline.image_block_ids)
        assert batch.inputs_embeds.shape == baseline.inputs_embeds.shape
    shifted = baseline.labels[0, 1:]
    valid = shifted.ne(data_args.ignore_index).nonzero(as_tuple=True)[0]
    assert shifted[valid][: len(text_ids)].tolist() == text_ids
    positions = valid[len(prefix_ids) : len(text_ids)]
    targets = shifted[positions]
    assert len(positions) > 0 and not bool(baseline.image_mask[0, positions].any())

    def logp(hidden):
        logits = model.lm_head(hidden[0, positions]).float()
        return float(logits.log_softmax(-1).gather(-1, targets[:, None]).sum())

    modules = reader_modules(model)
    layers = tuple(range(1, len(modules) + 1))
    hidden, self_outputs = run_and_capture(model, baseline, modules)
    baseline_logp = logp(hidden)
    self_logp = logp(run_with_patch(model, baseline, modules, self_outputs, positions, layers))
    assert abs(baseline_logp - self_logp) < 1e-4, "self patch changed result"
    del self_outputs
    result = {
        "baseline": baseline_logp,
        "self_patch_error": self_logp - baseline_logp,
        "donors": {},
    }
    for name in ("region_removed", "blank"):
        donor_hidden, outputs = run_and_capture(model, batches[name], modules)
        donor_logp = logp(donor_hidden)
        patched = {}
        for layer in layers:
            patched[str(layer)] = logp(
                run_with_patch(model, baseline, modules, outputs, positions, (layer,))
            )
        patched["all_target_queries"] = logp(
            run_with_patch(model, baseline, modules, outputs, positions, layers)
        )
        all_text = (~baseline.image_mask[0]).nonzero(as_tuple=True)[0]
        patched["all_text_queries"] = logp(
            run_with_patch(model, baseline, modules, outputs, all_text, layers)
        )
        # Separate-source text attention cannot read images outside this reader.
        assert abs(patched["all_text_queries"] - donor_logp) < 1e-4, (
            "all-text patch did not recover donor"
        )
        result["donors"][name] = {"donor_logp": donor_logp, "patched_logp": patched}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    result = {
        "manifest": manifest,
        "protocol": {
            "region": "gray ROI removal/ROI retention and 3x3 tile removal before each model's processor",
            "reader": "native only: replace independent image O output with region-removed or gray donor at candidate-predicting text rows, individually by layer and jointly",
            "scope": "two selected failure images; exploratory OOD interventions, not a representation sufficiency test",
            "sign": "intact margin minus patched margin > 0 means removed reader content favored correct over foil; effects are not additive",
        },
        "models": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.model:
        label, checkpoint = spec.split("=", 1)
        model, processor, _ = load_model(checkpoint, bf16=True)
        assert resolve_conv_mode(model.config, pretrained=checkpoint) == "plain"
        conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
        model.eval()
        native = model.model.vision_model is None
        if native:
            assert getattr(model.config, "source_conditional_separate_sources", False)
        arm = {"label": label, "checkpoint": checkpoint, "rows": []}
        result["models"].append(arm)
        for sample in manifest["samples"]:
            with Image.open(sample["image"]) as im:
                conditions = image_conditions(im.convert("RGB"), sample["bbox"])
            for fact in sample["facts"]:
                row = {"image_id": sample["image_id"], **fact, "regions": {}, "reader": {}}
                for name, image in conditions.items():
                    scores = {
                        choice: score(
                            model,
                            processor,
                            image,
                            fact["prefix"],
                            fact[choice],
                            verify=name == "intact",
                        )
                        for choice in ("correct", "wrong")
                    }
                    scores["margin"] = scores["correct"]["sum_logp"] - scores["wrong"]["sum_logp"]
                    row["regions"][name] = scores
                if native:
                    for choice in ("correct", "wrong"):
                        row["reader"][choice] = reader_effects(
                            model, processor, conditions, fact["prefix"], fact[choice]
                        )
                        assert (
                            abs(
                                row["reader"][choice]["baseline"]
                                - row["regions"]["intact"][choice]["sum_logp"]
                            )
                            < 1e-4
                        )
                arm["rows"].append(row)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                print(
                    label,
                    sample["image_id"],
                    fact["prefix"],
                    {k: round(v["margin"], 3) for k, v in row["regions"].items()},
                    flush=True,
                )
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
