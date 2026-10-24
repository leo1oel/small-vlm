"""GPU scorer for an immutable paper-heldout manifest (correct/shuffle/blank NLL)."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import torch
from caption_gradient_geometry import reference_inputs
from caption_visual_credit_map import score_condition, sha256
from paper_heldout_eval import aggregate, checkpoint_reader_scalars, scored_row
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


@contextlib.contextmanager
def paused(router):
    """Keep the image router's keep statistics to the correct-image forwards."""
    record = None if router is None else router.record
    if router is not None:
        router.record = None
    try:
        yield
    finally:
        if router is not None:
            router.record = record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--allow-unverified-overlap",
        action="store_true",
        help="Report as COCO validation, NOT proven training-disjoint heldout",
    )
    parser.add_argument(
        "--self-distill-path",
        choices=("single", "two_pass"),
        default="single",
        help="score a self-distilled model's single pass (inference) or two-pass path",
    )
    args = parser.parse_args()
    manifest_path = args.eval_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("caption_train_exclusion_proven") and not args.allow_unverified_overlap:
        raise RuntimeError(
            "held-out status relative to caption training is UNPROVEN; refusing GPU evaluation"
        )
    samples = manifest["samples"][: args.limit]
    model, processor, info = load_model(str(args.checkpoint), bf16=True)
    mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if mode != "plain":
        raise ValueError(f"expected original plain caption layout, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    model.eval()
    model.config.self_distill_eval_path = args.self_distill_path
    # Image-row router (routed X-dist): record its keep decisions on the correct images.
    router = getattr(model.model, "image_depth_router", None)
    if router is not None:
        router.start_recording()
    rows = []
    forward_validation = None
    for sample in samples:
        donor = manifest["samples"][sample["donor_index"]]
        with Image.open(args.eval_dir / sample["image"]) as image_handle:
            image = image_handle.convert("RGB")
        with Image.open(args.eval_dir / donor["image"]) as donor_handle:
            shuffled = donor_handle.convert("RGB").resize(image.size, Image.Resampling.BICUBIC)
        blank = Image.new("RGB", image.size, (128, 128, 128))
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            scored = []
            for condition, x in zip(("correct", "shuffled", "blank"), (image, shuffled, blank)):
                with contextlib.nullcontext() if condition == "correct" else paused(router):
                    scored.append(
                        score_condition(model, processor, x, input_ids, labels, data_args, 128)
                    )
        if not scored[0][0] == scored[1][0] == scored[2][0]:
            raise RuntimeError("target IDs changed across image conditions")
        if forward_validation is None:
            media = prepare_media_inputs(model, processor, [image], [], data_args)
            with (
                paused(router),
                torch.inference_mode(),
                torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
            ):
                direct = model(
                    input_ids=input_ids,
                    labels=labels,
                    attention_mask=torch.ones_like(input_ids),
                    use_cache=False,
                    return_dict=True,
                    **media,
                ).loss.float()
            measured = torch.tensor(float(np.mean(scored[0][1])), device=direct.device)
            torch.testing.assert_close(direct, measured, atol=1e-3, rtol=1e-3)
            forward_validation = {
                "key": sample["key"],
                "full_vlm_ce": direct.item(),
                "scorer_ce": measured.item(),
            }
        rows.append(
            scored_row(sample["key"], donor["key"], scored, processor.tokenizer.eos_token_id)
        )
        print(f"scored {len(rows)}/{len(samples)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_config_sha256": sha256(args.checkpoint / "config.json"),
                "weight_files_sha256": {
                    p.name: sha256(p) for p in sorted(args.checkpoint.glob("*.safetensors"))
                },
                "manifest_sha256": sha256(manifest_path),
                "prompt_layout": "plain <image>; original reference target and EOS contract",
                "caption_train_exclusion_proven": manifest["caption_train_exclusion_proven"],
                "overlap_audit": manifest["overlap_audit"],
                "sdpa_backend": "math",
                "blank_rgb": [128, 128, 128],
                "first_image_full_forward_validation": forward_validation,
                "final_saved_reader_scalars": checkpoint_reader_scalars(args.checkpoint),
                "self_distill_path": args.self_distill_path,
                "image_depth_router": router.summary() if router is not None else None,
                "aggregate": aggregate(rows, 10000, 20261002),
                "model_info": info,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
