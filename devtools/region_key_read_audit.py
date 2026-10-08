"""Read-only region-key restriction: preserve full-image visual computation."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


def region_keys(batch, image_size, bbox):
    xy = batch.image_position_ids[0]
    grid = xy.amax(0) + 1
    assert len(xy) == int(grid.prod()), "expected dense uncropped NaFlex grid"
    centers = (xy.float() + 0.5) / grid
    x, y, w, h = bbox
    iw, ih = image_size
    inside = (
        (centers[:, 0] >= x / iw)
        & (centers[:, 0] < (x + w) / iw)
        & (centers[:, 1] >= y / ih)
        & (centers[:, 1] < (y + h) / ih)
    )
    count = int(inside.sum())
    if count < 1 or count > int((~inside).sum()):
        raise ValueError(
            f"ROI needs 1..half of image keys for disjoint matched control, got {count}/{len(xy)}"
        )
    # Compact control around the furthest non-ROI patch; exact same key count.
    target_center = torch.tensor([(x + w / 2) / iw, (y + h / 2) / ih], device=xy.device)
    distance = (centers - target_center).square().sum(-1).masked_fill(inside, -1)
    anchor = centers[distance.argmax()]
    order = (centers - anchor).square().sum(-1).masked_fill(inside, float("inf")).argsort()
    control = torch.zeros_like(inside)
    control[order[:count]] = True
    assert int(control.sum()) == count and not bool((control & inside).any())
    masks = {}
    for name, selected in [("roi", inside), ("control", control), ("all", torch.ones_like(inside))]:
        mask = torch.zeros_like(batch.image_mask[0])
        mask[batch.image_mask[0]] = selected
        masks[name] = mask
    return masks, grid.tolist()


@contextmanager
def restrict_reader(model, batch, keys, visual_states):
    original = F.scaled_dot_product_attention
    state = {"layer": None, "calls": 0}
    handles = []

    def pre(module, args, kwargs):
        assert state["layer"] is None
        state.update(layer=module.layer_idx, calls=0)

    def post(module, args, output):
        assert state["calls"] == 2, "expected native and image-only SDPAs"
        state["layer"] = None

    def sdpa(q, k, v, *args, **kwargs):
        if state["layer"] is not None:
            state["calls"] += 1
            if state["calls"] == 2 and keys is not None:
                assert not args and kwargs["attn_mask"].dtype == torch.bool
                mask = kwargs["attn_mask"]
                allowed = batch.image_mask[:, None, :, None] | keys[None, None, None, :]
                changed = mask & allowed
                assert torch.equal(
                    changed[0, :, batch.image_mask[0]], mask[0, :, batch.image_mask[0]]
                )
                kwargs["attn_mask"] = changed
        return original(q, k, v, *args, **kwargs)

    def save(index):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            visual_states[index] = hidden[0, batch.image_mask[0]].detach().clone()

        return hook

    for index, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(post))
        handles.append(layer.register_forward_hook(save(index)))
    F.scaled_dot_product_attention = sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def evaluate(model, processor, image, bbox, fact):
    result = {"conditions": {}}
    for choice in ("correct", "wrong"):
        text = fact["prefix"] + fact[choice]
        prefix_ids = processor.tokenizer(fact["prefix"], add_special_tokens=False)["input_ids"]
        text_ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"]
        assert text_ids[: len(prefix_ids)] == prefix_ids
        ids, labels, data_args = reference_inputs(model, processor, text)

        def prepare(im):
            media = prepare_media_inputs(model, processor, [im], [], data_args)
            return prepare_backbone_batch(model, ids, torch.ones_like(ids), labels, media)

        batch = prepare(image)
        masks, grid = region_keys(batch, image.size, bbox)
        result.update(
            grid=grid, roi_keys=int(masks["roi"].sum()), image_keys=int(batch.image_mask.sum())
        )
        result["roi_grid_xy"] = batch.image_position_ids[0][
            masks["roi"][batch.image_mask[0]]
        ].tolist()
        result["control_grid_xy"] = batch.image_position_ids[0][
            masks["control"][batch.image_mask[0]]
        ].tolist()
        baseline_states = None
        x, y, w, h = bbox
        crop = image.crop((x, y, x + w, y + h))
        # Same crop/context and output budget, but remove detail unavailable at
        # the original full-image grid before cropping. Not a perfect causal
        # resolution control: interpolation differs and is explicitly reported.
        low = image.resize((grid[0] * 16, grid[1] * 16), Image.Resampling.BICUBIC).resize(
            image.size, Image.Resampling.BICUBIC
        )
        low_crop = low.crop((x, y, x + w, y + h))
        for condition in ("baseline", "all_keys", "roi", "control", "crop_lowres", "crop"):
            current = (
                prepare(crop if condition == "crop" else low_crop)
                if condition.startswith("crop")
                else batch
            )
            targets = current.labels[0, 1:]
            positions = targets.ne(data_args.ignore_index).nonzero(as_tuple=True)[0]
            assert targets[positions][: len(text_ids)].tolist() == text_ids
            selected = positions[len(prefix_ids) : len(text_ids)]
            gold = targets[selected]
            states = {}
            keys = masks.get("all" if condition == "all_keys" else condition)
            with restrict_reader(model, current, keys, states):
                hidden = run_backbone(model, current)
            if condition == "baseline":
                baseline_states = states
            elif not condition.startswith("crop"):
                assert all(torch.equal(states[i], baseline_states[i]) for i in states), (
                    "visual computation changed"
                )
            logits = model.lm_head(hidden[0, selected]).float()
            logp = logits.log_softmax(-1).gather(-1, gold[:, None]).squeeze(-1)
            result["conditions"].setdefault(condition, {})[choice] = {
                "sum_logp": float(logp.sum()),
                "mean_logp": float(logp.mean()),
                "tokens": gold.tolist(),
                "image_keys": int(current.image_mask.sum()),
            }
        assert result["conditions"]["baseline"][choice] == result["conditions"]["all_keys"][choice]
    for values in result["conditions"].values():
        values["margin"] = values["correct"]["sum_logp"] - values["wrong"]["sum_logp"]
        values["mean_margin"] = values["correct"]["mean_logp"] - values["wrong"]["mean_logp"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval().requires_grad_(False)
    assert getattr(model.config, "source_conditional_separate_sources", False)
    ip = processor.image_processor
    assert ip.patch_size == 16 and ip.pooling_kernel_size == 1
    assert not ip.fixed_grid_size and not ip.crop_to_square and not ip.pad_to_square
    assert resolve_conv_mode(model.config, pretrained=args.checkpoint) == "plain"
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    result = {
        "manifest": manifest,
        "checkpoint": args.checkpoint,
        "protocol": "full image unchanged for ROI/control masks; restrict only image-only SDPA on text queries in all28 layers; exact per-layer image-state identity; crop changes representation/context/resolution; lowres crop control approximates original pixel detail; not generation accuracy",
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for sample in manifest["samples"]:
        with Image.open(sample["image"]) as im:
            image = im.convert("RGB")
        for fact in sample["facts"]:
            row = {
                "image_id": sample["image_id"],
                **fact,
                **evaluate(model, processor, image, sample["bbox"], fact),
            }
            result["rows"].append(row)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(
                sample["image_id"],
                {k: round(v["margin"], 3) for k, v in row["conditions"].items()},
                flush=True,
            )


if __name__ == "__main__":
    main()
