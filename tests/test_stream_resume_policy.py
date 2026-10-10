"""A requeued streaming vision-distill run must not replay the stream head."""

import io
import json
import tarfile
from itertools import islice

import pytest
import torch
from PIL import Image

from vlm.data.dcvlm_distill import (
    DCVLM_RESUME_POLICY,
    MIXTURE_RESUME_POLICY,
    build_image_wds_vision_distill_loader,
    resumed_stream_seed,
)
from vlm.data.vision_distill_mixture import _BATCH_FIELDS, BalancedVisionDistillLoader
from vlm.train.vision_distill_trainer import validate_vision_distill_manifest
from vlm.vlm import _checkpoint_global_step


def _shards(root, count):
    paths = []
    for index in range(count):
        image = io.BytesIO()
        Image.new("RGB", (32, 32), (index * 20, 0, 0)).save(image, format="PNG")
        path = root / f"{index:06d}.tar"
        with tarfile.open(path, "w") as archive:
            info = tarfile.TarInfo(f"sample{index}.png")
            info.size = len(image.getvalue())
            archive.addfile(info, io.BytesIO(image.getvalue()))
        paths.append(path)
    return paths


def _red_levels(shards, seed, batches):
    loader = build_image_wds_vision_distill_loader(
        shards, batch_size=1, num_workers=0, shard_shuffle_size=len(shards), seed=seed
    )
    levels = []
    for batch in islice(loader, batches):
        rgb = batch["pixel_patches"][0][batch["pixel_attention_mask"][0]].reshape(-1, 3)
        levels.append(round(float(rgb[:, 0].mean()) * 255 / 20))
    return levels


def test_resumed_stream_draws_a_fresh_order_instead_of_replaying_the_head(tmp_path):
    shards = _shards(tmp_path, 12)
    fresh = _red_levels(shards, resumed_stream_seed(42, 0), 6)
    assert fresh == _red_levels(shards, 42, 6)
    requeued = _red_levels(shards, resumed_stream_seed(42, 500), 6)
    assert requeued == _red_levels(shards, resumed_stream_seed(42, 500), 6)
    assert requeued != fresh
    assert resumed_stream_seed(42, 500) != resumed_stream_seed(42, 1000)
    with pytest.raises(ValueError, match="non-negative"):
        resumed_stream_seed(42, -1)


class _ConstantSource:
    def __init__(self, value):
        self.value = value

    def __iter__(self):
        while True:
            yield {field: torch.full((4, 1), self.value) for field in _BATCH_FIELDS}


def test_resumed_mixture_continues_the_rotating_remainder():
    sources = {"imagenet": _ConstantSource(0), "dcvlm": _ConstantSource(1)}
    full = BalancedVisionDistillLoader(sources, batch_size=3)
    composition = [int(batch["pixel_patches"].eq(0).sum()) for batch in islice(iter(full), 6)]
    resumed = BalancedVisionDistillLoader(sources, batch_size=3, start_micro_batch=3)
    tail = [int(batch["pixel_patches"].eq(0).sum()) for batch in islice(iter(resumed), 3)]
    assert composition == [2, 1, 2, 1, 2, 1]
    assert tail == composition[3:]


@pytest.mark.parametrize(
    "legacy,current",
    [
        (
            "model_optimizer_exact; deterministic_data_stream_restarts_from_seed",
            DCVLM_RESUME_POLICY,
        ),
        (
            "model_optimizer_exact; source_streams_restart_from_seed; no_data_cursor_checkpoint",
            MIXTURE_RESUME_POLICY,
        ),
    ],
)
def test_pre_reseed_checkpoints_still_resume(tmp_path, legacy, current):
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps({"schema": 2, "dataset_resume_policy": legacy})
    )
    validate_vision_distill_manifest(str(tmp_path), {"schema": 2, "dataset_resume_policy": current})
    other = MIXTURE_RESUME_POLICY if current == DCVLM_RESUME_POLICY else DCVLM_RESUME_POLICY
    with pytest.raises(ValueError, match="dataset_resume_policy"):
        validate_vision_distill_manifest(
            str(tmp_path), {"schema": 2, "dataset_resume_policy": other}
        )


def test_checkpoint_global_step_reads_trainer_state(tmp_path):
    (tmp_path / "trainer_state.json").write_text(json.dumps({"global_step": 1234}))
    assert _checkpoint_global_step(str(tmp_path)) == 1234
    with pytest.raises(FileNotFoundError):
        _checkpoint_global_step(str(tmp_path / "missing"))
