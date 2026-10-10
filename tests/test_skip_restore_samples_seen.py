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
