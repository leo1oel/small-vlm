"""Per-image inference cost and parameter counts of checkpoints, on one GPU in one job.

For each --arm NAME=CHECKPOINT[@PATH[+SCHEDULE]] (PATH single or two_pass, the self-distill
path of vlm.inference.eval.set_self_distill_eval_path; SCHEDULE, two_pass only, the extra
e / t passes of devtools/extra_passes.py), on the first --images COCO-1000 images:

  parameters   every parameter by group: the LM's text weights, its visual experts, the
               embeddings and head, an external tower and connector, a two-pass teacher;
               `inference` counts the ones the arm's forward reads
  flops        `measured`: torch.utils.flop_counter over the caption prefill (model.generate
               of one token from the image prompt: tower, connector, every backbone pass),
               split into the LM head and everything else, as the code runs it (a routed
               ARM-E projection may also run its unused sibling); `minimal`: the image
               rows' FLOPs when each row runs only the weights it uses (analytic_flops)
  wall time    median milliseconds per image of the prefill, of one decode step (from a
               --decode-tokens generation), and of a teacher-forced scoring forward of the
               reference caption, CUDA-synchronized after --warmup images

Everything runs in bf16 with the SDPA math backend, as the CAPEval captions and the
COCO-1000 scorer do, one image at a time. Only arms measured in the same job on the same
GPU are comparable in wall time; FLOPs and parameters do not depend on the hardware.

  python devtools/inference_cost.py --arm n-dist=<ckpt> --arm s-two-pass=<ckpt>@two_pass \
      --arm x-dist=<ckpt> --output cost.json [--images 100]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from caption_gradient_geometry import reference_inputs
from extra_passes import SCHEDULE, ExtraPasses
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

from vlm.inference.eval import (
    SELF_DISTILL_PATHS,
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
    set_recursive_encode_iterations,
    set_self_distill_eval_path,
)
from vlm.utils import conversation as conversation_lib


def parameter_groups(model: Any, path: str) -> dict[str, Any]:
    """Parameter counts by group, and the count the arm's inference reads."""
    groups: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        if ".self_distill_teacher." in f".{name}":
            group = "two_pass_teacher"
        elif ".vision_model." in f".{name}":
            group = "external_tower"
        elif "mm_projector" in name or "connector" in name:
            group = "stem_or_connector"
        elif "embed_tokens" in name or name.startswith("lm_head"):
            group = "embeddings_and_head"
        elif "visual" in name:
            group = "lm_visual_experts"
        else:
            group = "lm_text_weights"
        groups[group] = groups.get(group, 0) + parameter.numel()
    total = sum(groups.values())
    unused = groups.get("two_pass_teacher", 0) if path == "single" else 0
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    tower = getattr(model.model, "vision_model", None)
    return {
        "by_group": groups,
        "total": total,
        "inference": total - unused,
        "tied_embeddings": tied,
        "lm_layers": len(model.model.layers),
        "external_tower_layers": None if tower is None else getattr(tower, "num_layers", None),
    }


def analytic_flops(
    model: Any, rows: int, path: str, extra: str = "", iterations: int = 0
) -> dict[str, int]:
    """Minimal FLOPs (2 per multiply-add) of one image's R rows, without the LM head.

    A layer costs each row its Q/K/V/O projections and FFN, plus 4 * heads * head_dim
    per attending (query, key) pair for scores and mixing. Encoding runs the image rows
    with every image row visible (the image_encoder mask, or a separate tower); reading
    runs them again as plain causal tokens (the two-pass second pass, X-dist's LM). The
    stem, a tower's readout and connector, and a two-pass teacher connector add one
    matrix product per row each. Text rows cost every arm the same and are left out.
    Each extra pass (``extra``, devtools/extra_passes.py) costs an e step one more
    encoding and a t step one more reading, plus the teacher connector it splices with.
    ``iterations`` is Arm L's looped encoding pass: K encodings instead of one, and
    K-1 inter-iteration steps each running every fuse layer's connector over the image
    rows (the last layer's being the teacher connector the splice already uses).
    """
    config = model.config
    hidden, inner = int(config.hidden_size), int(config.intermediate_size)
    heads, kv_heads = int(config.num_attention_heads), int(config.num_key_value_heads)
    head_dim = int(getattr(config, "head_dim", None) or hidden // heads)
    width = heads * head_dim
    per_row = 2 * (hidden * width + 2 * hidden * kv_heads * head_dim + width * hidden)
    per_row += 2 * 3 * hidden * inner
    layers = len(model.model.layers)
    tower = getattr(model.model, "vision_model", None)
    encode_layers = layers if tower is None else int(getattr(tower, "num_layers", layers))
    encode = encode_layers * (rows * per_row + 4 * width * rows * rows)
    read = layers * (rows * per_row + 2 * width * rows * (rows + 1))
    stem = teacher = loop = 0
    for name, module in model.named_modules():
        is_stem = name.endswith("patch_projection") or name.endswith("distill_projection")
        is_connector = "mm_projector" in name or "connector" in name
        if (is_stem or is_connector) and isinstance(module, torch.nn.Linear):
            flops = 2 * rows * module.in_features * module.out_features
            if "self_distill_teacher" in name:
                teacher += flops
            elif "recursive_encoder" in name:
                # Arm L's inter-iteration connectors run only between iterations, so
                # they must not land in the stem every arm pays once.
                loop += flops
            else:
                stem += flops
    connectors = stem + (teacher if path == "two_pass" else 0)
    if tower is None:
        backbone = encode + (read if path == "two_pass" else 0)
    else:
        backbone = encode + read
    loops = max(int(iterations), 1)
    between = (loops - 1) * (loop + teacher)
    result = {
        "encode": encode * loops,
        "read": backbone - encode,
        "stem_and_connectors": connectors + between,
        "total": backbone + connectors + (loops - 1) * encode + between,
    }
    if loops > 1:
        result["recursive_encode"] = {"iterations": loops, "between_iterations": between}
    if extra:
        steps = {"e": encode, "t": read + teacher}
        result["extra_passes"] = {"schedule": extra, "per_step": [steps[s] for s in extra]}
        result["total"] += sum(result["extra_passes"]["per_step"])
    return result


def backbone_lengths(model: Any) -> tuple[list[int], Any]:
    """Sequence lengths of every backbone call, and the hook's handle."""
    lengths: list[int] = []

    def hook(_module: Any, args: tuple, kwargs: dict) -> None:
        embeds = kwargs.get("inputs_embeds")
        ids = kwargs.get("input_ids", args[0] if args else None)
        lengths.append(int((embeds if embeds is not None else ids).shape[1]))

    return lengths, model.model.register_forward_pre_hook(hook, with_kwargs=True)


def synced(fn: Any) -> tuple[Any, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000.0


@torch.inference_mode()
def measure(
    checkpoint: Path,
    path: str,
    samples: list[dict[str, Any]],
    eval_dir: Path,
    decode_tokens: int,
    warmup: int,
    extra: str = "",
    iterations: int = 0,
) -> dict[str, Any]:
    model, processor, _ = load_model(str(checkpoint), bf16=True)
    model.eval()
    mode = resolve_conv_mode(model.config, pretrained=str(checkpoint))
    if mode != "plain":
        raise ValueError(f"expected the plain caption layout, got {mode}")
    # The COCO-1000 scorer's layout: the image, then the caption (reference_inputs).
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    set_self_distill_eval_path(model, path)
    if iterations:
        set_recursive_encode_iterations(model, iterations)
    probe = ExtraPasses(model, extra).install() if extra else None
    params = parameter_groups(model, path)
    prefill_ms, decode_ms, score_ms, rows, flops, head_flops = [], [], [], [], [], []
    passes = first_image_rows = 0
    torch.cuda.reset_peak_memory_stats()
    for index, sample in enumerate(samples):
        with Image.open(eval_dir / sample["image"]) as handle:
            image = handle.convert("RGB")
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        first = int(labels[0].ne(-100).nonzero()[0])
        prompt = input_ids[:, :first]
        if int(prompt.eq(data_args.image_token_index).sum()) != 1:
            raise ValueError("the caption prompt must hold the one image sentinel")
        media = prepare_media_inputs(model, processor, [image], [], data_args)

        def prefill(prompt=prompt, media=media):
            return model.generate(
                inputs=prompt,
                attention_mask=torch.ones_like(prompt),
                **media,
                max_new_tokens=1,
                do_sample=False,
            )

        def caption(prompt=prompt, media=media):
            return model.generate(
                inputs=prompt,
                attention_mask=torch.ones_like(prompt),
                **media,
                min_new_tokens=decode_tokens + 1,
                max_new_tokens=decode_tokens + 1,
                do_sample=False,
            )

        def score(input_ids=input_ids, media=media):
            return model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                use_cache=False,
                **media,
            )

        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            lengths, handle = backbone_lengths(model)
            try:
                if index == 0:
                    counter = FlopCounterMode(display=False)
                    with counter:
                        prefill()
                    counts = counter.get_flop_counts()
                    head = sum(
                        sum(per_op.values()) for name, per_op in counts.items() if "lm_head" in name
                    )
                    flops.append(counter.get_total_flops())
                    head_flops.append(head)
                    passes = len(lengths)
                else:
                    prefill()
            finally:
                handle.remove()
            # The prefill's backbone input: the prompt with its sentinel replaced by rows.
            n_rows = lengths[0] - prompt.shape[1] + 1
            _, p_ms = synced(prefill)
            _, c_ms = synced(caption)
            _, s_ms = synced(score)
        if index == 0:
            first_image_rows = n_rows
        if index >= warmup:
            prefill_ms.append(p_ms)
            decode_ms.append((c_ms - p_ms) / decode_tokens)
            score_ms.append(s_ms)
            rows.append(n_rows)
        print(
            f"[{index + 1}/{len(samples)}] prefill {p_ms:.1f} ms, caption {c_ms:.1f} ms", flush=True
        )
    total_flops, head = flops[0], head_flops[0]
    first_rows = first_image_rows
    result = {
        "checkpoint": str(checkpoint.resolve()),
        "self_distill_path": path,
        "parameters": params,
        "prefill_flops_first_image": {
            "total": total_flops,
            "lm_head": head,
            "without_lm_head": total_flops - head,
            "image_rows": first_rows,
            "backbone_passes": passes,
            "without_lm_head_per_image_row": None
            if not first_rows
            else (total_flops - head) / first_rows,
        },
        "minimal_flops_first_image": analytic_flops(model, first_rows, path, extra, iterations),
        "median_ms": {
            "prefill": statistics.median(prefill_ms),
            "decode_step": statistics.median(decode_ms),
            "score_forward": statistics.median(score_ms),
        },
        "mean_image_rows": statistics.fmean(rows),
        "images_timed": len(prefill_ms),
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    if probe is not None:
        result["extra_passes"] = probe.describe()
        probe.remove()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        help="NAME=CHECKPOINT[@PATH[:ITERATIONS][+SCHEDULE]]; :K is Arm L's encoding depth",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--coco1000", type=Path, default=None, help="default: $VLM_COCO1000")
    args = parser.parse_args()
    eval_dir = args.coco1000 or Path(os.environ["VLM_COCO1000"])
    samples = json.loads((eval_dir / "manifest.json").read_text())["samples"][
        : args.images + args.warmup
    ]
    arms = {}
    for spec in args.arm:
        name, _, rest = spec.partition("=")
        checkpoint, _, path = rest.partition("@")
        path, _, extra = (path or "single").partition("+")
        path, _, iterations = path.partition(":")
        if path not in SELF_DISTILL_PATHS:
            raise ValueError(f"{spec}: path must be one of {SELF_DISTILL_PATHS}")
        if extra and (path != "two_pass" or not SCHEDULE.fullmatch(extra)):
            raise ValueError(f"{spec}: extra passes are e / t steps on the two_pass path")
        arms[name] = measure(
            Path(checkpoint),
            path,
            samples,
            eval_dir,
            args.decode_tokens,
            args.warmup,
            extra,
            int(iterations or 0),
        )
        torch.cuda.empty_cache()  # the arm's model is gone once measure() returns
        print(json.dumps({name: arms[name]}, indent=2), flush=True)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "sdpa_backend": "math",
        "dtype": "bf16",
        "images": args.images,
        "warmup": args.warmup,
        "decode_tokens": args.decode_tokens,
        "arms": arms,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
