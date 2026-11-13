"""The sink check (README, The sink check): COCO-1000 with the sink row swapped.

A and M keep each sample's first image row (the attention sink) readable by second-pass
text in layers 1-14. After the first pass's bidirectional image attention that row has
read the whole image, so trained text could route image content through it. This runs
devtools/paper_heldout_score.py unchanged except for its per-sample scoring: in the
"correct" condition the second pass's input sink row is replaced by the sink row the
shuffled condition's donor image (resized to the image, so the layouts match) gives the
second pass, so the sink still works but carries another image. The shuffled and blank
conditions run as committed. The output is a coco1000.json whose "correct" rows are the
swapped ones, read against the arm's committed file with eval_stats' paired bootstrap.

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-10-p-early-read-arms/sink_check.py \
      <checkpoint> $VLM_COCO1000 <out>/coco1000-sink-swap.json --allow-unverified-overlap \
      --workers 1 --self-distill-path two_pass
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import paper_heldout_score as phs
import torch
from caption_gradient_geometry import reference_inputs
from caption_visual_credit_map import score_condition

from vlm.models.modeling_vlm import _second_pass_sink


@contextlib.contextmanager
def sink_rows(
    model: Any, store: dict[str, torch.Tensor], inject: torch.Tensor | None
) -> Iterator[None]:
    """Record (inject None) or replace the second pass's input sink row."""

    @contextlib.contextmanager
    def scope(_model: Any, image_block_ids: torch.Tensor | None) -> Iterator[None]:
        if image_block_ids is None or not bool(image_block_ids.ge(0).any()):
            yield
            return
        rows = _second_pass_sink(image_block_ids.ge(0))

        def hook(_module: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
            embeds = kwargs["inputs_embeds"]
            where = rows.to(embeds.device)
            if inject is None:
                store["row"] = embeds[where].detach().clone()
                return None
            if tuple(inject.shape) != tuple(embeds[where].shape):
                raise RuntimeError("the donor's sink row does not match the image's")
            kwargs["inputs_embeds"] = embeds.masked_scatter(
                where.unsqueeze(-1), inject.to(device=embeds.device, dtype=embeds.dtype)
            )
            return args, kwargs

        handle = model.model.register_forward_pre_hook(hook, with_kwargs=True, prepend=True)
        try:
            yield
        finally:
            handle.remove()

    if getattr(model, "_second_pass_intervention", None) is not None:
        raise RuntimeError("another second-pass intervention is installed")
    model._second_pass_intervention = scope
    try:
        yield
    finally:
        model._second_pass_intervention = None


def score_sample(state: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """paper_heldout_score.score_sample with the correct condition's sink row swapped."""
    model, processor = state["model"], state["processor"]
    if state["router"] is not None:
        raise ValueError("the sink check does not support the image router")
    image, shuffled, blank = item["images"]
    input_ids, labels, data_args = reference_inputs(model, processor, item["reference"])
    store: dict[str, torch.Tensor] = {}
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        with sink_rows(model, store, None):
            donor = score_condition(model, processor, shuffled, input_ids, labels, data_args, 128)
        with sink_rows(model, store, store["row"]):
            swapped = score_condition(model, processor, image, input_ids, labels, data_args, 128)
        scored = [
            swapped,
            donor,
            score_condition(model, processor, blank, input_ids, labels, data_args, 128),
        ]
    if not scored[0][0] == scored[1][0] == scored[2][0]:
        raise RuntimeError("target IDs changed across image conditions")
    return {"scored": scored, "forward_validation": None, "router": None}


if __name__ == "__main__":
    phs.score_sample = score_sample
    phs.main()
