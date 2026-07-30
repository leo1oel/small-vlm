"""Two-rank CPU regressions for count-weighted visual-next DDP reductions."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from vlm.models.modeling_vlm import distributed_counted_mean
from vlm.train.vlm_trainer import reduce_counted_components


class _ToyLossModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 4, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.proj(inputs)


def test_zero_counted_mean_preserves_graph_anchor():
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    loss, global_count = distributed_counted_mean(parameter * 0.0, 0)
    assert loss.item() == 0.0
    assert global_count.item() == 0.0
    loss.backward()
    assert parameter.grad is not None and parameter.grad.item() == 0.0


def _rank_data(rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    caption_x = (
        torch.tensor([[1.0, -0.5]])
        if rank == 0
        else torch.tensor([[0.2, 0.7], [-1.0, 0.3], [0.4, -0.9]])
    )
    caption_y = torch.tensor([1]) if rank == 0 else torch.tensor([0, 3, 2])
    # Rank 0 has no visual pairs while rank 1 does: both must still participate
    # in the same count collective and DDP graph.
    pair_x = torch.empty((0, 2)) if rank == 0 else torch.tensor([[-0.3, 0.8], [0.9, 0.1]])
    pair_y = torch.empty(0, dtype=torch.long) if rank == 0 else torch.tensor([1, 3])
    return caption_x, caption_y, pair_x, pair_y


def _distributed_worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        torch.manual_seed(7)
        model = DistributedDataParallel(_ToyLossModel())
        caption_x, caption_y, pair_x, pair_y = _rank_data(rank)
        logits = model(torch.cat((caption_x, pair_x)))
        caption_logits, pair_logits = logits.split((caption_x.shape[0], pair_x.shape[0]))
        caption_sum = F.cross_entropy(caption_logits, caption_y, reduction="sum")
        pair_sum = F.cross_entropy(pair_logits, pair_y, reduction="sum")
        caption_loss, _ = distributed_counted_mean(caption_sum, caption_y.numel())
        visual_loss, _ = distributed_counted_mean(pair_sum, pair_y.numel())
        (caption_loss + 0.3 * visual_loss).backward()

        # DDP gradient must equal a single concatenated global-token/global-pair reference.
        torch.manual_seed(7)
        reference = _ToyLossModel()
        rank0 = _rank_data(0)
        rank1 = _rank_data(1)
        cap_x = torch.cat((rank0[0], rank1[0]))
        cap_y = torch.cat((rank0[1], rank1[1]))
        pair_x_all = torch.cat((rank0[2], rank1[2]))
        pair_y_all = torch.cat((rank0[3], rank1[3]))
        ref_loss = F.cross_entropy(reference(cap_x), cap_y) + 0.3 * F.cross_entropy(
            reference(pair_x_all), pair_y_all
        )
        ref_loss.backward()
        assert torch.allclose(model.module.proj.weight.grad, reference.proj.weight.grad, atol=1e-6)

        # Logs use global sums/counts, and one non-finite rank makes the global flag zero.
        local = {
            "caption_ce_sum": caption_sum.detach(),
            "caption_valid_tokens": torch.tensor(float(caption_y.numel())),
            "visual_loss_sum": pair_sum.detach(),
            "visual_valid_pairs": torch.tensor(float(pair_y.numel())),
            "caption_finite": torch.tensor(1.0 if rank == 0 else 0.0),
        }
        reduced = reduce_counted_components(local, world_size=2)
        assert torch.allclose(reduced["caption_ce"], F.cross_entropy(reference(cap_x), cap_y))
        assert torch.allclose(
            reduced["visual_loss"], F.cross_entropy(reference(pair_x_all), pair_y_all)
        )
        assert reduced["caption_valid_tokens"].item() == 4
        assert reduced["visual_valid_pairs"].item() == 2
        assert reduced["caption_finite"].item() == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_global_counted_means_match_concatenated_reference(tmp_path: Path):
    init_file = str(tmp_path / "gloo-init")
    mp.start_processes(
        _distributed_worker,
        args=(init_file,),
        nprocs=2,
        join=True,
        start_method="spawn",
    )
