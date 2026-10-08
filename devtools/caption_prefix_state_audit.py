"""Compare native image rows across full and reset caption prefixes, without training."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import reference_inputs
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib


@torch.inference_mode()
def image_states(model, processor, image, prefix):
    ids, labels, args = reference_inputs(model, processor, prefix)
    media = prepare_media_inputs(model, processor, [image], [], args)
    batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), labels, media)
    output = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        output_hidden_states=True,
        use_cache=False,
        **media,
    )
    if output.hidden_states is None:
        raise RuntimeError("top-level forward did not return hidden states")
    states = [h[batch.image_mask].float().cpu() for h in output.hidden_states]
    if len(states) != len(model.model.layers) + 1:
        raise RuntimeError("unexpected hidden-state count")
    if not all(torch.isfinite(h).all() for h in states):
        raise RuntimeError("nonfinite image state")
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    if model.config.conversation_version != "plain":
        raise ValueError("audit expects a plain-caption checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    result = {
        "checkpoint": args.checkpoint,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "hidden_state_convention": "embedding, intermediate layer outputs, final-normalized output",
        "rows": [],
    }
    for sample in json.loads(args.manifest.read_text())["samples"]:
        for fact in sample["facts"]:
            if "sentence_reset" not in fact["prefixes"]:
                continue
            with Image.open(sample["image"]) as raw:
                image = raw.convert("RGB")
            original = image_states(model, processor, image, fact["prefixes"]["original"])
            reset = image_states(model, processor, image, fact["prefixes"]["sentence_reset"])
            comparisons = []
            for a, b in zip(original, reset, strict=True):
                if a.shape != b.shape:
                    raise RuntimeError("prefix changed image row shape")
                comparisons.append(
                    {
                        "shape": list(a.shape),
                        "exact_equal": torch.equal(a, b),
                        "max_abs_diff": float((a - b).abs().max()),
                        "relative_l2_diff": float((a - b).norm() / a.norm().clamp_min(1e-12)),
                    }
                )
            result["rows"].append(
                {"image_id": sample["image_id"], "site": fact["site"], "states": comparisons}
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
