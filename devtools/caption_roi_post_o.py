"""Match the actual reader-O output norm on the previously fixed ROI cohorts."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from attention_bridge_common import prepare_backbone_batch
from caption_natural_roi import box_mask
from caption_same_fact_diagnostic import explicit_prefix_ids
from caption_shape_roi import (
    CHECKPOINT,
    LAYERS,
    ReaderSDPAIntervention,
    run_condition,
    shape_key_masks,
)
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib

ROOT = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1")


class PostOIntervention(ReaderSDPAIntervention):
    def __init__(self, model, keys):
        # Validate before registering hooks; only this independent-O route is supported.
        for n in LAYERS:
            a = model.model.layers[n - 1].self_attn
            if (
                getattr(a, "_source_conditional_reuse_text_o", False)
                or getattr(a, "_source_conditional_reuse_visual_o", False)
                or getattr(a, "_source_shared_reader_o", None) is not None
                or hasattr(a, "conditional_image_output_scale")
            ):
                raise ValueError("post-O diagnostic requires unscaled independent reader O")
            if not isinstance(a.conditional_image_o_proj, torch.nn.Linear):
                raise ValueError("expected a linear reader O")
        super().__init__(model, keys)
        self.pending = None
        self.norm_audit = []
        for n in LAYERS:
            self.handles.append(
                model.model.layers[n - 1].self_attn.conditional_image_o_proj.register_forward_hook(
                    self._projected
                )
            )

    def _replacement(self, original, alternate):
        if self.pending is not None:
            raise RuntimeError("unconsumed reader message")
        self.pending = original.flatten(1).clone()
        return alternate  # No pre-O scaling: normalize actual projection instead.

    def _projected(self, module, args, output):
        if self.pending is None:  # exact full-mask self control
            return output
        reference_input = args[0].clone()
        reference_input[:, -1] = self.pending
        # Same full tensor shape and dtype as real O call; bypass module hooks.
        reference = F.linear(reference_input, module.weight, module.bias)[:, -1]
        target = reference.float().norm(dim=-1, keepdim=True)
        current = output[:, -1].float()
        before = current.norm(dim=-1, keepdim=True)
        if bool((before == 0).any()) or bool((target == 0).any()):
            raise RuntimeError("zero projected message norm")
        replacement = (current * (target / before)).to(output.dtype)
        after = replacement.float().norm(dim=-1, keepdim=True)
        error = ((after - target).abs() / target).max().item()
        if error > 0.01:
            raise RuntimeError(f"post-O norm mismatch {error}")
        self.norm_audit.append(
            {
                "layer": self.active,
                "query_length": output.shape[1],
                "reference": target.item(),
                "roi_before": before.item(),
                "matched": after.item(),
                "relative_error": error,
            }
        )
        result = output.clone()
        result[:, -1] = replacement
        self.pending = None
        return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", choices=("shape", "natural"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest_path = Path(
        "artifacts/fact-shapes-20260921/manifest.json"
        if args.cohort == "shape"
        else "artifacts/fact-path-manifest-20260921.json"
    )
    manifest = json.loads(manifest_path.read_text())
    sources = (
        [ROOT / f"fact-shape-roi-20260921-shard{s}.json" for s in (0, 1)]
        if args.cohort == "shape"
        else [ROOT / "fact-natural-roi-20260922.json"]
    )
    old = []
    for source in sources:
        data = json.loads(source.read_text())
        assert data["complete"] and data["checkpoint"] == CHECKPOINT
        old.extend(data["rows"])
    old.sort(key=lambda r: r["manifest_index"])
    assert len(old) == (96 if args.cohort == "shape" else 34)
    by_index = {r["manifest_index"]: r for r in old}
    model, processor, _ = load_model(CHECKPOINT, bf16=True)
    model.eval().requires_grad_(False)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    out = {
        "complete": False,
        "cohort": args.cohort,
        "checkpoint": CHECKPOINT,
        "layers": list(LAYERS),
        "norm_reference": "unrestricted image message at same current intervened history, post reader O",
        "input_sha256": {
            str(x): hashlib.sha256(x.read_bytes()).hexdigest()
            for x in [manifest_path, *sources, Path(__file__)]
        },
        "rows": [],
    }
    for previous in old:
        i = previous["manifest_index"]
        row = manifest["rows"][i]
        with Image.open(Path(manifest["image_root"]) / row["image"]) as source:
            image = source.convert("RGB")
        ids, data_args = explicit_prefix_ids(model, processor, row["prefix"])
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
        other = previous["other_manifest_index"]
        if args.cohort == "shape":
            masks = shape_key_masks(batch, row, manifest["rows"][other])
            masks["other_roi"] = masks.pop("other_shape_roi")
        else:
            masks = {"self": batch.image_mask[0], "own_roi": box_mask(batch, previous["boxes"])}
            if other is not None:
                masks["other_roi"] = box_mask(batch, by_index[other]["boxes"])
        conditions = {}
        for name, keys in {"baseline": None, **masks}.items():
            conditions[name] = run_condition(
                model,
                processor,
                image,
                row,
                keys,
                manifest["colors"],
                intervention_type=PostOIntervention,
            )
            if name in ("own_roi", "other_roi"):
                condition = conditions[name]
                if len(condition["norm_audit"]) != sum(condition["coverage"].values()):
                    raise RuntimeError("post-O normalization did not cover every reader call")
        # Reproduce prior pre-O run too: catches refactor/loader drift.
        conditions["pre_o_repeat"] = run_condition(
            model, processor, image, row, masks["own_roi"], manifest["colors"]
        )
        for new, prior in (
            ("baseline", "baseline"),
            ("self", "baseline"),
            ("pre_o_repeat", "own_roi"),
        ):
            for field in ("token_ids", "prefill_color_logprobs"):
                if conditions[new][field] != previous["conditions"][prior][field]:
                    raise RuntimeError(f"historical identity failure {i}/{new}/{field}")
        out["rows"].append(
            {"manifest_index": i, **row, "other_manifest_index": other, "conditions": conditions}
        )
        args.output.write_text(json.dumps(out, indent=2) + "\n")
        print(i, {k: v["text"] for k, v in conditions.items()}, flush=True)
    out["complete"] = True
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
