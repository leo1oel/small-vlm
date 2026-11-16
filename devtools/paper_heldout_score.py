"""GPU scorer for an immutable paper-heldout manifest (correct/shuffle/blank NLL).

--workers runs that many scorer processes on the GPU (eval_workers.ItemPool); each sample
is still scored alone, so its numbers do not depend on it. --two-pass-split NAME scores one
of C1's second-pass conditions of the two-pass path (devtools/two_pass_split.py), and
--extra-passes SCHEDULE runs extra passes before its reading pass (devtools/extra_passes.py).
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from caption_gradient_geometry import reference_inputs
from caption_visual_credit_map import score_condition, sha256
from eval_workers import ItemPool, default_workers
from extra_passes import add_arguments as add_extra_pass_arguments
from extra_passes import install_from_args as install_extra_passes
from paper_heldout_eval import aggregate, checkpoint_reader_scalars, scored_row
from PIL import Image
from read_cut import add_arguments as add_read_cut_arguments
from read_cut import install_from_args as install_read_cut
from two_pass_split import add_arguments as add_split_arguments
from two_pass_split import install_from_args as install_split

from vlm.inference.eval import (
    SELF_DISTILL_PATHS,
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
    set_recursive_encode_iterations,
    set_self_distill_eval_path,
)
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


def setup_scorer(
    checkpoint: Path,
    self_distill_path: str,
    split: tuple[str, int, Path | None] | None = None,
    extra: tuple[str, Path | None] | None = None,
    recursive_iterations: int = 0,
    read_cut: str | None = None,
) -> dict[str, Any]:
    model, processor, info = load_model(str(checkpoint), bf16=True)
    mode = resolve_conv_mode(model.config, pretrained=str(checkpoint))
    if mode != "plain":
        raise ValueError(f"expected original plain caption layout, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    model.eval()
    set_self_distill_eval_path(model, self_distill_path)
    if recursive_iterations:
        set_recursive_encode_iterations(model, recursive_iterations)
        info = {**info, "recursive_iterations": recursive_iterations}
    probe = None if split is None else install_split(model, *split)
    if probe is not None:
        info = {**info, "two_pass_split": probe.describe()}
    passes = None if extra is None else install_extra_passes(model, *extra)
    if passes is not None:
        info = {**info, "extra_passes": passes.describe()}
    cut = install_read_cut(model, read_cut)
    if cut is not None:
        info = {**info, "read_cut": cut.describe()}
    # Image-row router (routed X-dist): record its keep decisions on the correct images.
    router = getattr(model.model, "image_depth_router", None)
    return {"model": model, "processor": processor, "info": info, "router": router}


def scorer_info(state: dict[str, Any], _item: None) -> tuple[dict[str, Any], int]:
    return state["info"], state["processor"].tokenizer.eos_token_id


def load_sample(item: dict[str, Any]) -> dict[str, Any]:
    """The sample's image, its donor resized to it, and a blank image of its size."""
    with Image.open(item["image"]) as image_handle:
        image = image_handle.convert("RGB")
    with Image.open(item["donor_image"]) as donor_handle:
        shuffled = donor_handle.convert("RGB").resize(image.size, Image.Resampling.BICUBIC)
    blank = Image.new("RGB", image.size, (128, 128, 128))
    return {**item, "images": (image, shuffled, blank)}


def score_sample(state: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """The three conditions' (targets, per-token NLL), the full-model check when asked,
    and the router's kept and total image rows per layer on the correct image."""
    model, processor, router = state["model"], state["processor"], state["router"]
    image, shuffled, blank = item["images"]
    if router is not None:
        router.start_recording()
    input_ids, labels, data_args = reference_inputs(model, processor, item["reference"])
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        scored = []
        for condition, x in zip(("correct", "shuffled", "blank"), (image, shuffled, blank)):
            with contextlib.nullcontext() if condition == "correct" else paused(router):
                scored.append(
                    score_condition(model, processor, x, input_ids, labels, data_args, 128)
                )
    if not scored[0][0] == scored[1][0] == scored[2][0]:
        raise RuntimeError("target IDs changed across image conditions")
    forward_validation = None
    if item["validate"]:
        # The scorer must equal the model's own forward. A read cut reaches the two
        # sides unevenly -- a single-pass cut lives in the prepared-batch helper, a
        # reading-pass cut inside the model's forward -- so the check runs with the
        # cut disarmed, on the committed path, and rescores the sample to do it.
        cut = getattr(model, "_read_cut", None)
        with contextlib.nullcontext() if cut is None else cut.disarmed():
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
            if cut is None:
                plain = scored[0][1]
            else:
                with (
                    paused(router),
                    torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
                ):
                    plain = score_condition(
                        model, processor, image, input_ids, labels, data_args, 128
                    )[1]
            measured = torch.tensor(float(np.mean(plain)), device=direct.device)
            torch.testing.assert_close(direct, measured, atol=1e-3, rtol=1e-3)
        forward_validation = {
            "key": item["key"],
            "full_vlm_ce": direct.item(),
            "scorer_ce": measured.item(),
            "read_cut_disarmed": cut is not None,
        }
    record = None if router is None else router.record
    return {"scored": scored, "forward_validation": forward_validation, "router": record}


def router_summary(state: dict[str, Any], record: dict[str, list[int]]) -> dict[str, Any]:
    """The router's summary of the kept and total rows summed over every sample."""
    router = state["router"]
    router.record = record
    return router.summary()


def probe_header(described: dict[str, Any], maps: Path | None) -> dict[str, Any]:
    header = dict(described)
    if maps is not None:
        header["maps"] = str(maps.resolve())
        header["maps_sha256"] = sha256(maps)
    return header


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
        choices=SELF_DISTILL_PATHS,
        default="single",
        help="score a self-distilled model's single pass (inference) or two-pass path",
    )
    add_split_arguments(parser)
    add_extra_pass_arguments(parser)
    add_read_cut_arguments(parser)
    parser.add_argument(
        "--recursive-iterations",
        type=int,
        default=0,
        help="score a looped-encoder (Arm L) checkpoint at this encoding depth "
        "(vlm.inference.eval.set_recursive_encode_iterations); 0 keeps its trained depth",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="scorer processes sharing the GPU (default $VLM_EVAL_WORKERS or 1)",
    )
    args = parser.parse_args()
    manifest_path = args.eval_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("caption_train_exclusion_proven") and not args.allow_unverified_overlap:
        raise RuntimeError(
            "held-out status relative to caption training is UNPROVEN; refusing GPU evaluation"
        )
    samples = manifest["samples"][: args.limit]
    work = [
        {
            "key": sample["key"],
            "reference": sample["reference"],
            "image": args.eval_dir / sample["image"],
            "donor_image": args.eval_dir / manifest["samples"][sample["donor_index"]]["image"],
            "validate": index == 0,
        }
        for index, sample in enumerate(samples)
    ]
    rows = []
    forward_validation = None
    router_record: dict[str, list[int]] | None = None
    split = None
    if args.two_pass_split is not None:
        split = (args.two_pass_split, args.two_pass_split_boundary, args.two_pass_split_maps)
    extra = (args.extra_passes, args.extra_passes_maps) if args.extra_passes is not None else None
    setup: tuple[Any, ...] = (
        args.checkpoint,
        args.self_distill_path,
        split,
        extra,
        args.recursive_iterations,
        args.read_cut,
    )
    with ItemPool(setup_scorer, setup, args.workers) as pool:
        ((_, (info, eos_token_id)),) = pool.map(scorer_info, [None])
        results = pool.map(score_sample, work, load_sample)
        for sample, (_, result) in zip(samples, results, strict=True):
            donor = manifest["samples"][sample["donor_index"]]
            if result["forward_validation"] is not None:
                forward_validation = result["forward_validation"]
            if result["router"] is not None:
                if router_record is None:
                    router_record = {k: [0] * len(v) for k, v in result["router"].items()}
                for key, counts in result["router"].items():
                    router_record[key] = [
                        a + b for a, b in zip(router_record[key], counts, strict=True)
                    ]
            rows.append(scored_row(sample["key"], donor["key"], result["scored"], eos_token_id))
            print(f"scored {len(rows)}/{len(samples)}", flush=True)
        router = None
        if router_record is not None:
            ((_, router),) = pool.map(router_summary, [router_record])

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
                **(
                    {}
                    if args.two_pass_split is None
                    else {
                        "two_pass_split": probe_header(
                            info["two_pass_split"], args.two_pass_split_maps
                        )
                    }
                ),
                **(
                    {}
                    if args.extra_passes is None
                    else {
                        "extra_passes": probe_header(info["extra_passes"], args.extra_passes_maps)
                    }
                ),
                "image_depth_router": router,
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
