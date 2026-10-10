"""Degenerate auxiliary-loss paths must still join the counted all-reduce.

compute_text_image_read_nce returned before distributed_counted_mean on a rank
with fewer than two read pairs, and the visual-effect, attention-routing and
K/V-interface losses did the same on image-free or query-free microbatches. The
other ranks' all-reduce then paired with the wrong collective, so global counts
were silently wrong and a later collective deadlocked (audit 3, section 3.10).
"""

import datetime
import multiprocessing
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vlm.models import get_dynamic_vlm
from vlm.models.modeling_vlm import compute_text_image_read_nce, distributed_counted_mean

LOCAL_COUNT = 5
# Counted all-reduces each loss performs on its non-degenerate path.
CALLS = {"read_nce": 1, "visual_effect": 1, "attention_routing": 1, "kv_interface": 2}


def _degenerate_call(name):
    """Run one loss's degenerate (image-free or pair-free) path."""
    causal, _ = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    hidden = torch.randn(1, 4, 8, requires_grad=True)
    if name == "read_nce":
        loss, _ = compute_text_image_read_nce(nn.Linear(8, 8), hidden, torch.zeros(1, 4), None)
        return loss
    if name == "visual_effect":
        stub = SimpleNamespace(config=SimpleNamespace())
        loss, _ = causal.compute_visual_effect_distill_loss(
            stub, hidden, None, None, None, None, torch.zeros(1, 4), None, *([None] * 6)
        )
        return loss
    if name == "attention_routing":
        stub = SimpleNamespace(model=SimpleNamespace(layers=[0, 1]), config=SimpleNamespace())
        captures = [{"hidden_states": hidden}, {"hidden_states": hidden}]
        loss, _ = causal.compute_attention_routing_distill_loss(
            stub, captures, hidden, None, None, None, None, None, torch.zeros(1, 4), *([None] * 6)
        )
        return loss
    stub = SimpleNamespace(config=SimpleNamespace(kv_interface_layers=[1]))
    loss, _ = causal.compute_kv_interface_distill_loss(
        stub, {1: hidden}, {1: hidden}, None, *([None] * 6)
    )
    return loss


def _worker(rank, name, init_file, results):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        if rank == 0:
            loss = _degenerate_call(name)
            assert float(loss) == 0.0 and loss.requires_grad
            counts = []
        else:  # the collective sequence of the non-degenerate path
            counts = [
                float(distributed_counted_mean(torch.ones(()), LOCAL_COUNT)[1])
                for _ in range(CALLS[name])
            ]
        sentinel = torch.tensor([float(rank + 1)])
        torch.distributed.all_reduce(sentinel)
        results[rank] = (counts, float(sentinel))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("name", list(CALLS))
def test_degenerate_rank_joins_the_counted_all_reduce(tmp_path, name):
    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager:
        results = manager.dict()
        processes = [
            context.Process(target=_worker, args=(rank, name, tmp_path / "init", results))
            for rank in range(2)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(60)
        assert all(process.exitcode == 0 for process in processes), [p.exitcode for p in processes]
        results = dict(results)
    # Rank 0 contributes zero rows, so the global count is rank 1's alone.
    assert results[1][0] == [float(LOCAL_COUNT)] * CALLS[name]
    assert results[0][1] == results[1][1] == 3.0
