"""A resume that skips the energon loader restore must keep counting samples_seen.

The one-shot .skip_energon_restore_once path restarted the run-cumulative
counter at zero, so a run that resumed this way logged 474,719 samples seen
when it had consumed about 1.317M.
"""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from vlm.train.vlm_trainer import checkpoint_cumulative_local_samples


def _args(rank, world):
    return SimpleNamespace(process_index=rank, world_size=world)


def _checkpoint(tmp_path, world, counts, logged=842_102):
    for rank, count in enumerate(counts):
        torch.save(
            {
                "loader_state": None,
                "world_size": world,
                "num_workers": 2,
                "cumulative_local_samples": count,
            },
            tmp_path / f"energon_state_rank{rank}.pt",
        )
    history = [
        {"step": 13999, "samples_seen": logged - 60},
        {"step": 14000, "samples_seen": logged},
    ]
    (tmp_path / "trainer_state.json").write_text(json.dumps({"log_history": history}))
    return str(tmp_path)


def test_same_topology_carries_each_rank_count(tmp_path):
    ckpt = _checkpoint(tmp_path, 2, [421_000, 421_102])
    assert checkpoint_cumulative_local_samples(ckpt, _args(0, 2)) == 421_000
    assert checkpoint_cumulative_local_samples(ckpt, _args(1, 2)) == 421_102


def test_changed_or_unreadable_state_puts_the_logged_total_on_rank0(tmp_path):
    ckpt = _checkpoint(tmp_path, 2, [421_000, 421_102])
    assert checkpoint_cumulative_local_samples(ckpt, _args(0, 4)) == 842_102
    assert checkpoint_cumulative_local_samples(ckpt, _args(3, 4)) == 0
    (tmp_path / "energon_state_rank0.pt").write_bytes(b"not a torch file")
    assert checkpoint_cumulative_local_samples(ckpt, _args(0, 2)) == 842_102


def test_skip_branch_in_train_uses_the_carried_count():
    source = Path(__file__).resolve().parents[1] / "src/vlm/train/train.py"
    branch = next(
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.If) and ast.unparse(node.test) == "skip_stream_restore"
    )
    assert "checkpoint_cumulative_local_samples(resume_ckpt" in ast.unparse(branch.body)


def _carry_worker(rank, init_file, ckpt, out_dir):
    import datetime

    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        carried = checkpoint_cumulative_local_samples(ckpt, _args(rank, 2))
        (Path(out_dir) / f"rank{rank}").write_text(str(carried))
    finally:
        torch.distributed.destroy_process_group()


def test_one_unreadable_rank_makes_every_rank_fall_back_together(tmp_path):
    """On the real incomplete baseline checkpoint-7000 only rank 0's payload was
    missing: rank 0 carried the logged total and the other ranks added their own
    counts, logging 714,555 samples against a true 408,242 (audit 3, 3.13)."""
    import multiprocessing

    ckpt = _checkpoint(tmp_path, 2, [421_000, 421_102])
    (tmp_path / "energon_state_rank0.pt").unlink()
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_carry_worker, args=(rank, tmp_path / "init", ckpt, tmp_path))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(120)
    assert all(process.exitcode == 0 for process in processes)
    carried = [int((tmp_path / f"rank{rank}").read_text()) for rank in range(2)]
    assert carried == [842_102, 0]
