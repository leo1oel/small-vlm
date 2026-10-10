"""Auxiliary caption terms are DDP-global token means, like the CE (audit 3, 3.11).

aux-exit CE (``total_k / n_valid``), the legacy grounding hinge and spectral
decoupling divided by rank-local counts, so DDP averaged per-rank means: a token
on a sparse rank weighed more than one on a busy rank, and an empty rank halved
the term's weight.
"""

import datetime
import multiprocessing

import pytest
import torch
from test_caption_structure import inputs, tiny_model

TERMS = {
    "aux_exit": dict(aux_exit_layers=[1], aux_exit_weight=0.25),
    "grounding": dict(grounding_weight=0.5, grounding_corruption="blank"),
    "spectral_decoupling": dict(spectral_decoupling_weight=0.1),
}


def _batch(rank):
    batch = inputs()
    torch.manual_seed(100 + rank)
    batch["images"] = [torch.randn(4, 48)]
    if rank == 1:  # a sparse rank: one supervised token instead of six
        batch["labels"][0, :-1] = -100
    return batch


def _model(term):
    model = tiny_model(loss_chunk_size=3, **TERMS[term])
    model.config._attn_implementation = "sdpa_xmodal"
    return model.train()


def _gradient(model, batch):
    model.zero_grad()
    model(**batch).loss.backward()
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def _supervised(batch):
    return int(batch["labels"][:, 1:].ne(-100).sum())


def _worker(rank, term, init_file, out_dir):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        gradient = _gradient(_model(term), _batch(rank))
        torch.distributed.all_reduce(gradient)
        torch.save(gradient / 2, f"{out_dir}/rank{rank}.pt")  # what DDP applies
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("term", list(TERMS))
def test_two_rank_gradient_equals_the_global_token_objective(tmp_path, term):
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_worker, args=(rank, term, tmp_path / "init", tmp_path))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(120)
    assert all(process.exitcode == 0 for process in processes)
    ddp = torch.load(tmp_path / "rank0.pt")

    # Single process: each microbatch's loss is (CE_sum + w * aux_sum) / n, so the
    # global-token objective weights each microbatch gradient by n / N.
    batches = [_batch(rank) for rank in range(2)]
    counts = [_supervised(batch) for batch in batches]
    assert counts == [6, 1]
    model = _model(term)
    expected = sum(
        _gradient(model, batch) * count / sum(counts)
        for batch, count in zip(batches, counts, strict=True)
    )
    torch.testing.assert_close(ddp, expected, rtol=2e-5, atol=1e-6)
