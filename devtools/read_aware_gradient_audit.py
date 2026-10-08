"""Read-only CE/distillation gradient audit through the real full-VLM forward."""

import argparse
import gc
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
from caption_gradient_geometry import reference_inputs
from PIL import Image
from run_vlm_with_sdpa_backend import configure_sdpa_backends

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib
from vlm.vlm import attach_distill_teacher


def parameter_group(name):
    if ".proj_visual." in name:
        projection = re.search(r"self_attn\.([qkvo])_proj", name).group(1)
        layer = int(re.search(r"layers\.(\d+)", name).group(1)) + 1
        return f"visual_{projection}", layer
    if "conditional_image_o_proj" in name:
        return "reader_o", int(re.search(r"layers\.(\d+)", name).group(1)) + 1
    if name.startswith("model.connector."):
        return "stem", None
    if name.startswith("visual_distill_head."):
        return "distill_head", None
    return None


def geometry(parameters, ce, distill):
    groups = defaultdict(lambda: [0.0, 0.0, 0.0])
    for (name, _), a, b in zip(parameters, ce, distill, strict=True):
        group, layer = parameter_group(name)
        aa = float(a.square().sum()) if a is not None else 0.0
        bb = float(b.square().sum()) if b is not None else 0.0
        ab = float((a * b).sum()) if a is not None and b is not None else 0.0
        keys = [group, f"{group}/L{layer}"] if layer else [group]
        if group.startswith("visual_") or group == "stem":
            keys.append("writer_total")
        for key in keys:
            for i, value in enumerate((aa, bb, ab)):
                groups[key][i] += value
    return {
        key: {
            "ce_norm": math.sqrt(aa),
            "distill_norm": math.sqrt(bb),
            "cosine": ab / math.sqrt(aa * bb) if aa * bb > 0 else None,
            "ce_to_distill_norm": math.sqrt(aa / bb) if bb > 0 else None,
            "joint_dot_distill": bb + ab,
            "dot": ab,
        }
        for key, (aa, bb, ab) in groups.items()
    }


def audit(checkpoint, manifest, eval_dir):
    model, processor, _ = load_model(str(checkpoint), bf16=True)
    assert model.config.native_image_rope
    assert model.config.visual_distill_method == "siglip2_final"
    assert model.config.plain_caption_terminal == "eos"
    assert model.config.plain_caption_read_token
    assert model.config.attention_dropout == 0
    assert not model.config.vision_distill_continue
    weight = float(model.config.visual_distill_weight)
    assert weight == 1.0
    attach_distill_teacher(model)
    model.train()
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    parameters = []
    for name, p in model.named_parameters():
        p.requires_grad_(parameter_group(name) is not None)
        if p.requires_grad:
            parameters.append((name, p))
    teacher = model._distill_teacher[0]
    assert not any(p.requires_grad for p in teacher.model.parameters())
    original_loss = model.compute_distill_loss
    original_encode = teacher.encode_naflex
    captured = {}

    def capture_loss(*args, **kwargs):
        loss, comps = original_loss(*args, **kwargs)
        captured["distill"] = loss
        captured["components"] = {k: float(v) for k, v in comps.items()}
        blocks = kwargs["image_block_ids"]
        captured["image_rows"] = int((blocks >= 0).sum())
        return loss, comps

    def capture_teacher(patches, mask, shapes):
        raw = captured["raw"]
        coords = captured["coords"]
        n = len(raw)
        assert int(mask.sum()) == n
        assert torch.equal(patches[0, :n], raw.to(patches).mul(2).sub(1))
        assert shapes[0].tolist() == [int(coords[:, 1].max()) + 1, int(coords[:, 0].max()) + 1]
        targets = original_encode(patches, mask, shapes)
        assert targets.shape[-1] == 1152 and torch.isfinite(targets).all()
        captured["target_shape"] = list(targets.shape)
        captured["target_rms"] = float(targets[mask.bool()].float().square().mean().sqrt())
        return targets

    model.compute_distill_loss = capture_loss
    teacher.encode_naflex = capture_teacher
    sums = {
        key: [torch.zeros_like(p, device="cpu", dtype=torch.float32) for _, p in parameters]
        for key in ("ce", "distill")
    }
    rows = []
    total_tokens = total_patches = 0
    for sample in manifest["samples"]:
        with Image.open(eval_dir / sample["image"]) as source:
            image = source.convert("RGB")
        ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        captured.clear()
        captured.update(raw=media["images"][0], coords=media["image_position_ids"][0])
        output = model(
            input_ids=ids,
            labels=labels,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            **media,
        )
        d_loss = captured["distill"] * weight
        ce_loss = output.loss - d_loss
        assert torch.isfinite(ce_loss) and torch.isfinite(d_loss)
        targets = int((labels != -100).sum())
        patches = len(media["images"][0])
        assert captured["image_rows"] == patches
        grads = {}
        for key, loss in (("ce", ce_loss), ("distill", d_loss)):
            values = torch.autograd.grad(
                loss, [p for _, p in parameters], retain_graph=key == "ce", allow_unused=True
            )
            grads[key] = [v.detach().float().cpu() if v is not None else None for v in values]
            for dest, value in zip(sums[key], grads[key], strict=True):
                if value is not None:
                    dest.add_(value, alpha=targets if key == "ce" else patches)
            del values
        rows.append(
            {
                "key": sample["key"],
                "target_tokens": targets,
                "patches": patches,
                "ce": float(ce_loss),
                "distill": float(d_loss),
                "target_shape": captured["target_shape"],
                "target_rms": captured["target_rms"],
                "components": captured["components"],
                "geometry": geometry(parameters, grads["ce"], grads["distill"]),
            }
        )
        total_tokens += targets
        total_patches += patches
        print(checkpoint, sample["key"], rows[-1]["geometry"]["writer_total"], flush=True)
        del grads, output, ce_loss, d_loss, media
        captured.clear()
        gc.collect()
    for key, count in (("ce", total_tokens), ("distill", total_patches)):
        for value in sums[key]:
            value.div_(count)
    result = {
        "checkpoint": str(checkpoint),
        "samples": rows,
        "pooled_batch_geometry": geometry(parameters, sums["ce"], sums["distill"]),
        "config": {
            k: v
            for k, v in model.config.to_dict().items()
            if k.startswith(("visual_distill", "vision_distill_continue"))
        },
        "trainable_parameters": {n: p.numel() for n, p in parameters},
    }
    with (checkpoint / "model.safetensors").open("rb") as f:
        result["checkpoint_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    del model, processor, sums, parameters, teacher
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_sdpa_backends()
    torch.set_num_threads(8)
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    result = {
        "protocol": "No optimizer/update. Frozen original LM; visual QKVO/stem/reader O/head trainable. "
        "Canonical training forward; CE=total-weighted-distill; per-sample and token/patch pooled gradients. "
        "Small fixed real ReCap diagnostic, not a held-out quality benchmark or Adam-update simulation.",
        "manifest": str(args.eval_set_dir / "manifest.json"),
        "models": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for checkpoint in args.checkpoint:
        result["models"].append(audit(checkpoint, manifest, args.eval_set_dir))
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
