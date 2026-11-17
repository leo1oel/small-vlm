"""Score caption CE under image counterfactuals to measure image use.

For each manifest sample (image + reference caption, plain template) the
checkpoint is scored with a full model forward under several conditions, on the
same targets: every caption token after the first plus the EOS terminal (the
text-only input has no row that could predict the first caption token).

Conditions
  image         the real image
  text_blocked  the real image, text-query -> image-key attention removed at
                every layer (cross_modal_text_image_gate = 0); image rows,
                routing and positions are unchanged (image_encoder models only)
  gate=<g>      the real image with text->image attention scaled by g
  text_only     no image at all
  gray          constant 127/255 RGB image of the same size
  shuffled      another sample's image, resized to this image's size

--self-distill-path two_pass scores a self-distilled (Arm S) checkpoint's two-pass
path (vlm.inference.eval.set_self_distill_eval_path): the image conditions read the
single pass's final image rows with a second pass, and text_only runs the second pass
alone. text_blocked and the gates are dropped there: the image_encoder mask keeps the
first pass's image rows off the text, and the second pass has no text-image gate, so
they would equal the image condition by construction. --two-pass-split NAME scores one
of C1's second-pass conditions instead (devtools/two_pass_split.py); text_only is the
second pass alone and is the same under every condition. --extra-passes SCHEDULE runs
extra passes before the two-pass path's reading pass (devtools/extra_passes.py); text_only
has no image rows and is again unchanged. --read-cut scores under E1's prefix/suffix
text-query -> image-key cut (devtools/read_cut.py), armed on the model's own forward with
ReadCut.model_forward since this scorer does not go through run_prepared_backbone;
text_blocked and the gates are dropped under a cut, because the gate and the cut act on
the same edges.

Writes one JSON line per sample with per-condition NLL sums and the shared
target-token count. --workers runs that many scorer processes on the GPU
(eval_workers.ItemPool); each sample is still scored alone and written in order.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from eval_workers import ItemPool, default_workers
from extra_passes import add_arguments as add_extra_pass_arguments
from extra_passes import install_from_args as install_extra_passes
from PIL import Image
from read_cut import add_arguments as add_read_cut_arguments
from read_cut import install_from_args as install_read_cut
from two_pass_split import add_arguments as add_split_arguments
from two_pass_split import install_from_args as install_split

from vlm.data.dataset import preprocess
from vlm.inference.eval import (
    SELF_DISTILL_PATHS,
    _data_args_from_config,
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
    set_recursive_encode_iterations,
    set_self_distill_eval_path,
)
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", default="image,text_blocked,text_only,gray,shuffled")
    parser.add_argument("--gates", default="", help="comma-separated gates in (0, 1)")
    parser.add_argument(
        "--base-gate",
        type=float,
        default=None,
        help="gate used for image/gray/shuffled; default: the checkpoint's saved gate",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-caption-tokens", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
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
    return parser.parse_args()


def caption_ids(processor, data_args, caption: str, max_tokens: int) -> list[int]:
    sources = [
        [{"from": "human", "value": data_args.image_token}, {"from": "gpt", "value": caption}]
    ]
    encoded = preprocess(sources, processor.tokenizer, data_args, has_image=True)
    ids = encoded["input_ids"][0].tolist()
    if ids[0] != data_args.image_token_index:
        raise ValueError(f"expected the plain layout to start with the image token, got {ids[:4]}")
    caption_and_eos = ids[1:]
    if max_tokens and len(caption_and_eos) - 1 > max_tokens:
        caption_and_eos = caption_and_eos[:max_tokens] + caption_and_eos[-1:]
    return caption_and_eos


@torch.inference_mode()
def score(model, ids: list[int], media: dict | None, image_token_index: int) -> tuple[float, float]:
    """Return (sum NLL over caption[1:] + EOS, NLL of the first caption token or nan)."""
    device = model.device
    tokens = ([image_token_index] if media is not None else []) + ids
    input_ids = torch.tensor([tokens], device=device)
    outputs = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        use_cache=False,
        return_dict=True,
        **(media or {}),
    )
    logits = outputs.logits[0]
    count = len(ids)
    # The caption occupies the last `count` positions of the spliced sequence.
    tail = logits[-count:]
    targets = torch.tensor(ids[1:], device=device)
    nll = F.cross_entropy(tail[:-1].float(), targets, reduction="sum").item()
    first = float("nan")
    if media is not None:
        first = F.cross_entropy(
            logits[-count - 1 : -count].float(), targets.new_tensor(ids[:1])
        ).item()
    return nll, first


def setup_scorer(
    checkpoint: Path,
    bf16: bool,
    conditions: list[str],
    gates: list[float],
    base: float | None,
    self_distill_path: str = "single",
    split: tuple[str, int, Path | None] | None = None,
    extra: tuple[str, Path | None] | None = None,
    recursive_iterations: int = 0,
    read_cut: str = "none",
) -> dict[str, Any]:
    """One process's model and the conditions and gates it can score.

    A read cut is armed for the life of this process, which scores one condition set,
    so every image-bearing forward below is cut on the checkpoint's own masks.
    """
    model, processor, _ = load_model(str(checkpoint), bf16=bf16)
    model.eval()
    set_self_distill_eval_path(model, self_distill_path)
    if recursive_iterations:
        set_recursive_encode_iterations(model, recursive_iterations)
    cut = install_read_cut(model, read_cut)
    if cut is not None:
        # Armed for the life of this process, which scores one condition and exits.
        cut.arm_model_forward()
        if not cut.armed_on_forward:
            raise RuntimeError("the read cut did not stay armed on the model's forward")
    probe = None if split is None else install_split(model, *split)
    passes = None if extra is None else install_extra_passes(model, *extra)
    mode = resolve_conv_mode(model.config, pretrained=str(checkpoint))
    if mode != "plain":
        raise ValueError(f"expected plain caption checkpoints, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    data_args = _data_args_from_config(model.config)
    xmodal = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    source_routed = str(getattr(model.config, "source_routed_attention_mode", "none") or "none")
    can_gate = (
        xmodal == "image_encoder"
        and source_routed == "none"
        and self_distill_path == "single"
        # The gate rebuilds the cut's own edges as an additive log(g) bias, so the two
        # would compound; a full cut is what text_blocked already means.
        and cut is None
    )
    dropped: list[str] = []
    if not can_gate:
        dropped = [c for c in conditions if c == "text_blocked"] + [f"gate={g}" for g in gates]
        conditions = [c for c in conditions if c != "text_blocked"]
        gates = []
    saved_gate = float(getattr(model.config, "cross_modal_text_image_gate", 1.0))
    return {
        "model": model,
        "processor": processor,
        "data_args": data_args,
        "can_gate": can_gate,
        "conditions": conditions,
        "gates": gates,
        "dropped": dropped,
        "xmodal": xmodal,
        "source_routed": source_routed,
        "saved_gate": saved_gate,
        "base_gate": saved_gate if base is None else base,
        "self_distill_path": self_distill_path,
        "two_pass_split": None if probe is None else probe.describe(),
        "extra_passes": None if passes is None else passes.describe(),
        "read_cut": None if cut is None else cut.describe(),
    }


def scorer_plan(state: dict[str, Any], _item: None) -> dict[str, Any]:
    keys = (
        "conditions",
        "gates",
        "dropped",
        "xmodal",
        "source_routed",
        "saved_gate",
        "base_gate",
        "self_distill_path",
        "two_pass_split",
        "extra_passes",
        "read_cut",
    )
    return {key: state[key] for key in keys}


def load_sample(item: dict[str, Any]) -> dict[str, Any]:
    with Image.open(item["image"]) as handle:
        image = handle.convert("RGB")
    return {**item, "picture": image}


def score_sample(state: dict[str, Any], item: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    """One sample's row, and the full-model check of the scorer when asked."""
    model, processor, data_args = state["model"], state["processor"], state["data_args"]
    conditions, base_gate, saved_gate = state["conditions"], state["base_gate"], state["saved_gate"]

    def set_gate(value: float) -> None:
        if state["can_gate"]:
            model.config.cross_modal_text_image_gate = value

    image = item["picture"]
    ids = caption_ids(processor, data_args, item["reference"], item["max_caption_tokens"])
    row = {"key": item["key"], "target_tokens": len(ids) - 1}

    def media_for(picture):
        return prepare_media_inputs(model, processor, [picture], [], data_args)

    real_media = media_for(image)
    row["image_tokens"] = (
        int(real_media["images"][0].shape[0])
        if isinstance(real_media.get("images"), list)
        else None
    )
    for condition in conditions:
        if condition == "text_only":
            set_gate(base_gate)
            row["text_only"], _ = score(model, ids, None, data_args.image_token_index)
            continue
        if condition == "image":
            set_gate(base_gate)
            media = real_media
        elif condition == "text_blocked":
            set_gate(0.0)
            media = real_media
        elif condition == "gray":
            set_gate(base_gate)
            media = media_for(Image.new("RGB", image.size, (127, 127, 127)))
        elif condition == "shuffled":
            set_gate(base_gate)
            with Image.open(item["donor_image"]) as handle:
                donor = handle.convert("RGB").resize(image.size, Image.Resampling.BICUBIC)
            media = media_for(donor)
            row["donor_key"] = item["donor_key"]
        else:
            raise ValueError(f"unknown condition {condition}")
        row[condition], row[f"{condition}_first"] = score(
            model, ids, media, data_args.image_token_index
        )
    for gate in state["gates"]:
        set_gate(gate)
        row[f"gate={gate:g}"], _ = score(model, ids, real_media, data_args.image_token_index)
    set_gate(saved_gate)
    validation = None
    if item["validate"] and "image" in conditions:
        # The full-model training loss on [image]+caption+EOS must equal
        # this scorer's mean over all caption targets incl. the first.
        set_gate(base_gate)
        input_ids = torch.tensor([[data_args.image_token_index, *ids]], device=model.device)
        labels = input_ids.clone()
        labels[0, 0] = -100
        with torch.inference_mode():
            loss = model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                labels=labels,
                use_cache=False,
                return_dict=True,
                **real_media,
            ).loss.item()
        set_gate(saved_gate)
        mine = (row["image"] + row["image_first"]) / len(ids)
        validation = {"key": item["key"], "model_loss": loss, "scorer": mine}
    return row, validation


def main() -> None:
    args = parse_args()
    conditions = [c for c in args.conditions.split(",") if c]
    gates = [float(g) for g in args.gates.split(",") if g]
    manifest = json.loads((args.eval_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.limit or None]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        done = {json.loads(line)["key"] for line in args.output.read_text().splitlines() if line}
    work = []
    for index, sample in enumerate(samples):
        if sample["key"] in done:
            continue
        donor_sample = samples[(index + 1) % len(samples)]
        work.append(
            {
                "key": sample["key"],
                "reference": sample["reference"],
                "image": args.eval_dir / sample["image"],
                "donor_key": donor_sample["key"],
                "donor_image": args.eval_dir / donor_sample["image"],
                "max_caption_tokens": args.max_caption_tokens,
                "validate": not work,
                "index": index,
            }
        )
    split = None
    if args.two_pass_split is not None:
        split = (args.two_pass_split, args.two_pass_split_boundary, args.two_pass_split_maps)
    extra = (args.extra_passes, args.extra_passes_maps) if args.extra_passes is not None else None
    setup = (
        args.checkpoint,
        args.bf16,
        conditions,
        gates,
        args.base_gate,
        args.self_distill_path,
        split,
        extra,
        args.recursive_iterations,
        args.read_cut,
    )
    with ItemPool(setup_scorer, setup, args.workers) as pool:
        ((_, plan),) = pool.map(scorer_plan, [None])
        if plan["dropped"]:
            print(
                f"skipping {plan['dropped']}: mask mode {plan['xmodal']}, "
                f"source routing {plan['source_routed']}, path {plan['self_distill_path']}"
            )
        header = {
            "checkpoint": str(args.checkpoint.resolve()),
            "saved_gate": plan["saved_gate"],
            "base_gate": plan["base_gate"],
            "dtype": "bf16" if args.bf16 else "fp32",
            "conditions": plan["conditions"],
            "gates": plan["gates"],
            "max_caption_tokens": args.max_caption_tokens,
        }
        if args.self_distill_path != "single":
            header["self_distill_path"] = args.self_distill_path
        if args.recursive_iterations:
            header["recursive_iterations"] = args.recursive_iterations
        if plan["two_pass_split"] is not None:
            header["two_pass_split"] = plan["two_pass_split"]
            if args.two_pass_split_maps is not None:
                header["two_pass_split"]["maps"] = str(args.two_pass_split_maps.resolve())
        if plan["read_cut"] is not None:
            header["read_cut"] = plan["read_cut"]
        if plan["extra_passes"] is not None:
            header["extra_passes"] = plan["extra_passes"]
            if args.extra_passes_maps is not None:
                header["extra_passes"]["maps"] = str(args.extra_passes_maps.resolve())
        args.output.with_suffix(".header.json").write_text(json.dumps(header, indent=2) + "\n")
        start = time.time()
        with args.output.open("a") as sink:
            for item, (row, validation) in pool.map(score_sample, work, load_sample):
                if validation is not None:
                    print(
                        f"validation: model loss {validation['model_loss']:.5f} "
                        f"scorer {validation['scorer']:.5f}",
                        flush=True,
                    )
                    header["validation"] = validation
                    args.output.with_suffix(".header.json").write_text(
                        json.dumps(header, indent=2) + "\n"
                    )
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                means = {
                    k: round(v / row["target_tokens"], 3)
                    for k, v in row.items()
                    if isinstance(v, float) and not k.endswith("_first")
                }
                print(
                    f"[{item['index'] + 1}/{len(samples)}] {item['key']} {means} "
                    f"({time.time() - start:.0f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
