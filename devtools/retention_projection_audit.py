"""In-memory writer-only SGD interventions, not an Adam or training-quality test."""

import argparse
import json
import math
from pathlib import Path

import torch
from caption_gradient_geometry import reference_inputs
from PIL import Image
from read_aware_gradient_audit import geometry, parameter_group
from run_vlm_with_sdpa_backend import configure_sdpa_backends

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib
from vlm.vlm import attach_continued_distill_teacher


def project(ce, retention):
    """Global Euclidean projection onto non-increasing-retention half-space."""
    dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(ce, retention, strict=True))
    norm2 = sum(float(b.double().square().sum()) for b in retention)
    scale = min(dot, 0.0) / norm2 if norm2 else 0.0
    return [a - scale * b for a, b in zip(ce, retention, strict=True)]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_sdpa_backends()
    torch.manual_seed(42)
    model, processor, _ = load_model(args.checkpoint, bf16=False, device="cuda")
    assert model.config.vision_distill_continue
    assert model.config.source_routed_attention_mode == "conditional_image_reader"
    assert model.config.attention_dropout == 0
    attach_continued_distill_teacher(model)
    model.train()  # The canonical loss/splice enables retention only in training mode.
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    parameters = []
    for name, p in model.named_parameters():
        group = parameter_group(name)
        active = group is not None and (group[0].startswith("visual_") or group[0] == "stem")
        p.requires_grad_(active)
        if active:
            parameters.append((name, p))
    assert parameters
    base = [p.detach().clone() for _, p in parameters]
    captured = {}
    original = model.compute_continued_distill_loss

    def capture(*a, **kw):
        result = original(*a, **kw)
        captured["retention"] = result[0]
        return result

    model.compute_continued_distill_loss = capture
    eval_dir = Path("/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set")
    samples = json.loads((eval_dir / "manifest.json").read_text())["samples"][:8]
    batches = []
    for sample in samples:
        ids, labels, data = reference_inputs(model, processor, sample["reference"])
        with Image.open(eval_dir / sample["image"]) as source:
            media = prepare_media_inputs(model, processor, [source.convert("RGB")], [], data)
        batches.append(
            dict(
                input_ids=ids,
                labels=labels,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                **media,
            )
        )
    tokens = [int(b["labels"].ne(-100).sum()) for b in batches]
    patches = [len(b["images"][0]) for b in batches]

    def losses(batch):
        captured.clear()
        out = model(**batch)
        ret = captured.pop("retention")
        ce = out.loss - float(model.config.vision_distill_continue_weight) * ret
        assert torch.isfinite(ce) and torch.isfinite(ret)
        return ce, ret

    def measure():
        with torch.no_grad():
            return [[float(x) for x in losses(b)] for b in batches]

    before = measure()
    grads = [[torch.zeros_like(p) for _, p in parameters] for _ in range(2)]
    per_sample = []
    for i, batch in enumerate(batches[:4]):
        objectives = losses(batch)
        current = []
        for j, objective in enumerate(objectives):
            values = torch.autograd.grad(
                objective, [p for _, p in parameters], retain_graph=j == 0, allow_unused=True
            )
            values = [
                v.detach() if v is not None else torch.zeros_like(p)
                for v, (_, p) in zip(values, parameters, strict=True)
            ]
            weight = tokens[i] / sum(tokens[:4]) if j == 0 else patches[i] / sum(patches[:4])
            for total, value in zip(grads[j], values, strict=True):
                total.add_(value, alpha=weight)
            current.append(values)
        per_sample.append(geometry(parameters, *current))
        del objectives, current, values
    projected = project(*grads)
    norm = lambda xs: math.sqrt(sum(float(x.double().square().sum()) for x in xs))
    ce_norm, projected_norm = norm(grads[0]), norm(projected)
    assert ce_norm > 0
    directions = {
        "ce": grads[0],
        "projected": projected,
        "joint": [
            a + float(model.config.vision_distill_continue_weight) * b
            for a, b in zip(*grads, strict=True)
        ],
    }
    if projected_norm > 0:
        directions["ce_matched_projected_norm"] = [g * (projected_norm / ce_norm) for g in grads[0]]
    report = dict(
        checkpoint=args.checkpoint,
        protocol="FP32 writer-only SGD; first4 fit, next4 transfer; not guaranteed held out; no checkpoint writes",
        keys=[s["key"] for s in samples],
        tokens=tokens,
        patches=patches,
        before=before,
        per_sample_geometry=per_sample,
        pooled_geometry=geometry(parameters, *grads),
        retained_ce_norm_fraction=projected_norm / ce_norm,
        interventions=[],
    )
    try:
        for fraction in (1e-5, 1e-4, 1e-3):
            step = fraction * norm(base) / ce_norm
            for name, direction in directions.items():
                with torch.no_grad():
                    for (_, p), initial, d in zip(parameters, base, direction, strict=True):
                        p.copy_(initial - step * d)
                row = dict(direction=name, ce_relative_step=fraction, step=step, after=measure())
                report["interventions"].append(row)
                print(json.dumps(row), flush=True)
    finally:
        with torch.no_grad():
            for (_, p), initial in zip(parameters, base, strict=True):
                p.copy_(initial)
    after_restore = measure()
    torch.testing.assert_close(
        torch.tensor(after_restore), torch.tensor(before), atol=1e-6, rtol=1e-6
    )
    report.update(
        restored=True, complete=True, peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
