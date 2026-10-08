"""Read-only, fixed-site test of routing an existing reader message around FFN."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from caption_conditional_reader_causal_audit import (
    prepare_batch,
    reader_modules,
    target_position,
    token_scores,
    visual_targets,
)
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


@contextmanager
def ffn_intervention(model, position, layers, mode, capture=None):
    """Change only one predictor row; leave the attention residual intact for bypass.

    normal: z + F(N(z)); bypass: z + F(N(z-v)); zero: z-v + F(N(z-v)).
    Here v is the existing EXTRA reader output, not the mixed attention message.
    """
    if mode not in ("normal", "bypass", "zero"):
        raise ValueError(mode)
    handles, messages, calls = [], {}, {}

    def reader(index):
        def hook(_m, _a, out):
            calls[index] = calls.get(index, 0) + 1
            messages[index] = out[0, position].detach().clone()
            if mode == "zero" and index in layers:
                changed = out.clone()
                changed[0, position] = 0
                return changed

        return hook

    def norm(index):
        def hook(_m, args):
            if mode == "bypass" and index in layers:
                changed = args[0].clone()
                changed[0, position] -= messages[index]
                return (changed, *args[1:])

        return hook

    def boundary(index):
        def hook(_m, _a, out):
            if capture is not None:
                capture[index] = out[0, position].detach().clone()

        return hook

    try:
        for index, layer in enumerate(model.model.layers, 1):
            handles.append(
                layer.self_attn.conditional_image_o_proj.register_forward_hook(reader(index))
            )
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(norm(index)))
            handles.append(layer.register_forward_hook(boundary(index)))
        yield
        if calls != {i: 1 for i in range(1, len(model.model.layers) + 1)}:
            raise RuntimeError(f"expected one uncached forward per reader: {calls}")
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path("/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set")
    target_file = Path("artifacts/caption-audits/functionality12-manual-regions.json")
    manifest_file = root / "manifest.json"
    samples = json.loads(manifest_file.read_text())["samples"]
    targets, _ = visual_targets(target_file, {str(s["key"]) for s in samples})
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model, processor, _ = load_model(args.checkpoint, bf16=False, device="cuda")
    reader_modules(model)
    result = dict(
        checkpoint=args.checkpoint,
        complete=False,
        rows=[],
        manifest_sha256=hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
        target_sha256=hashlib.sha256(target_file.read_bytes()).hexdigest(),
        protocol="fixed12, one gold visual token/image; FP32; target row only; frozen real-baseline strongest non-gold competitor; local logit lens is not calibrated; not CAPEval",
    )
    bands = [(i,) for i in (1, 8, 15, 22, 28)] + [tuple(range(1, 29))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        ids, labels, data = reference_inputs(model, processor, sample["reference"])
        image = Image.open(root / sample["image"]).convert("RGB")
        batch = prepare_batch(model, processor, image, ids, labels, data)
        target, pos, gold, ledger = target_position(
            model, processor, sample["reference"], batch, targets[str(sample["key"])]
        )
        baseline_hidden = run_backbone(model, batch)
        base, competitor = token_scores(model, baseline_hidden, pos, gold)
        row = dict(
            key=sample["key"],
            word=target["word"],
            selection_ledger=ledger,
            competitor=processor.tokenizer.decode([competitor.item()]),
            conditions={},
        )
        for name, source in [
            ("correct", image),
            ("gray", Image.new("RGB", image.size, (127, 127, 127))),
        ]:
            current = prepare_batch(model, processor, source, ids, labels, data)
            if not torch.equal(current.image_block_ids, batch.image_block_ids):
                raise RuntimeError("image geometry drift")
            normal_states = {}
            with ffn_intervention(model, pos, (), "normal", normal_states):
                hidden = run_backbone(model, current)
            if name == "correct":
                torch.testing.assert_close(hidden, baseline_hidden, atol=0, rtol=0)
            scores, _ = token_scores(model, hidden, pos, gold, competitor)
            conditions = dict(normal=scores, interventions=[])
            for band in bands:
                for mode in ("bypass", "zero"):
                    states = {}
                    with ffn_intervention(model, pos, band, mode, states):
                        hidden = run_backbone(model, current)
                    scored, _ = token_scores(model, hidden, pos, gold, competitor)
                    local = None
                    if len(band) == 1:
                        index = band[0]
                        # Apply the same final norm/unembedding to both local states.
                        direction = (
                            model.lm_head.weight[gold.item()]
                            - model.lm_head.weight[competitor.item()]
                        )
                        local = float(
                            (
                                (
                                    model.model.norm(states[index])
                                    - model.model.norm(normal_states[index])
                                )
                                * direction
                            ).sum()
                        )
                    conditions["interventions"].append(
                        dict(layers=list(band), mode=mode, scores=scored, local_margin_change=local)
                    )
            row["conditions"][name] = conditions
        result["rows"].append(row)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(sample["key"], target["word"], "done", flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
