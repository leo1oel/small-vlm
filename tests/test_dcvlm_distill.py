import io
import json
import tarfile
from itertools import islice

from PIL import Image

from vlm.data.dcvlm_distill import (
    build_dcvlm_vision_distill_loader,
    dcvlm_dataset_provenance,
)


def _image_bytes(color: tuple[int, int, int], image_format: str) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(output, format=image_format)
    return output.getvalue()


def _add_bytes(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(content)
    archive.addfile(info, io.BytesIO(content))


def test_dcvlm_loader_skips_text_and_expands_multi_image_records(tmp_path) -> None:
    shard_root = tmp_path / "shards" / "000"
    shard_root.mkdir(parents=True)
    shard = shard_root / "000000.tar"
    with tarfile.open(shard, "w") as archive:
        _add_bytes(archive, "sample0.0.jpg", _image_bytes((255, 0, 0), "JPEG"))
        _add_bytes(archive, "sample0.1.png", _image_bytes((0, 0, 255), "PNG"))
        _add_bytes(archive, "sample0.conversations.txt", b"ignored")
        _add_bytes(archive, "sample1.conversations.txt", b"text only")
    (tmp_path / "dataset_info.json").write_text(
        json.dumps(
            {
                "name": "dcvlm_baseline_flat_shuffled",
                "num_shards": 10_752,
                "num_samples": 103_985_276,
                "total_length_tokens": 200_000_655_832,
                "globally_shuffled": True,
            }
        )
    )

    provenance = dcvlm_dataset_provenance(shard_root)
    assert provenance["available_shard_count"] == 1
    assert provenance["available_first_shard"] == 0
    loader = build_dcvlm_vision_distill_loader(
        shard_root,
        batch_size=2,
        num_workers=0,
        shard_shuffle_size=1,
        seed=40,
    )
    batches = list(islice(loader, 3))
    assert len(batches) == 3
    batch = batches[0]
    assert batch["pixel_patches"].shape == (2, 256, 768)
    assert batch["pixel_attention_mask"].all(dim=1).sum().item() == 0
    first_rgb = batch["pixel_patches"][0][batch["pixel_attention_mask"][0]].reshape(-1, 3)
    second_rgb = batch["pixel_patches"][1][batch["pixel_attention_mask"][1]].reshape(-1, 3)
    assert first_rgb[:, 0].mean() > first_rgb[:, 2].mean()
    assert second_rgb[:, 2].mean() > second_rgb[:, 0].mean()


def test_dcvlm_loader_repeats_each_rank_worker_shard_split(tmp_path, monkeypatch) -> None:
    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    for index in range(4):
        with tarfile.open(shard_root / f"{index:06d}.tar", "w") as archive:
            _add_bytes(
                archive,
                f"sample{index}.0.jpg",
                _image_bytes((index * 50, 0, 0), "JPEG"),
            )

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("NUM_WORKERS", "2")
    for rank in range(2):
        monkeypatch.setenv("RANK", str(rank))
        for worker in range(2):
            monkeypatch.setenv("WORKER", str(worker))
            loader = build_dcvlm_vision_distill_loader(
                shard_root,
                batch_size=1,
                num_workers=0,
                shard_shuffle_size=1,
                seed=40,
            )
            batches = list(islice(loader, 3))
            assert len(batches) == 3
            assert all(batch["pixel_patches"].shape == (1, 256, 768) for batch in batches)


def test_webdataset_loader_accepts_standard_single_image_keys(tmp_path) -> None:
    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    with tarfile.open(shard_root / "000000.tar", "w") as archive:
        _add_bytes(archive, "000000001.jpg", _image_bytes((0, 255, 0), "JPEG"))
        _add_bytes(archive, "000000001.json", b"{}")
        _add_bytes(archive, "000000001.txt", b"ignored caption")

    loader = build_dcvlm_vision_distill_loader(
        shard_root,
        batch_size=1,
        num_workers=0,
        shard_shuffle_size=1,
        seed=40,
    )
    batch = next(iter(loader))
    assert batch["pixel_patches"].shape == (1, 256, 768)
    rgb = batch["pixel_patches"][0][batch["pixel_attention_mask"][0]].reshape(-1, 3)
    assert rgb[:, 1].mean() > rgb[:, 0].mean()
