"""The streamed Stage-1 mixture (vlm.data.hf_stream_distill): the weighted schedule, the
exclusion filter, multi-page images and resume, on local parquet and tar files."""

import io
import json
import tarfile
from itertools import islice

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from vlm.data.hf_stream_distill import (
    CarryQuotaScheduler,
    HFStreamStateCallback,
    ResumableMapLoader,
    build_stream_mix_loader,
    decode_frames,
    load_stream_state,
    scheduled_totals,
    stream_sources_from_config,
)
from vlm.data.image_hash import ExclusionHashes, dhash_pair, sorted_unique_pairs

_FIELDS = ("pixel_patches", "pixel_attention_mask")


def _picture(index: int, size=(64, 48)) -> Image.Image:
    """A distinct image per index whose background red level encodes the index."""
    image = Image.new("RGB", size, (2 * index, 40, 255 - 2 * index))
    draw = ImageDraw.Draw(image)
    left, top = 4 + index % 5 * 8, 4 + index % 7 * 3
    draw.rectangle([left, top, left + 14, top + 16], fill=(250, 250, 250))
    return image


def _encode(image: Image.Image, image_format: str = "PNG") -> bytes:
    output = io.BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def _red(batch: dict, row: int) -> int:
    """Recover _picture's index from a row through its background, the median red."""
    rgb = batch["pixel_patches"][row][batch["pixel_attention_mask"][row]].reshape(-1, 3)
    return round(float(rgb[:, 0].median()) * 255 / 2)


def _parquet_source(root, offset: int, files: int = 2, rows: int = 24) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "data").mkdir(parents=True)
    for file in range(files):
        images = [
            {"bytes": _encode(_picture(offset + file * rows + row)), "path": None}
            for row in range(rows)
        ]
        table = pa.table({"image": images, "label": list(range(rows))})
        pq.write_table(table, root / "data" / f"train-{file:05d}.parquet")


def _tar_source(root, offset: int, files: int = 2, rows: int = 24) -> None:
    root.mkdir(parents=True)
    for file in range(files):
        with tarfile.open(root / f"train-{file:04d}.tar", "w") as archive:
            for row in range(rows):
                index = offset + file * rows + row
                for name, payload in (
                    (f"{index:06d}.jpg", _encode(_picture(index), "PNG")),
                    (f"{index:06d}.txt", b"caption ignored"),
                ):
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    archive.addfile(info, io.BytesIO(payload))


def _sources(tmp_path, *, weights=(3, 1), workers=1, shuffle_buffer=1):
    _parquet_source(tmp_path / "parquet", offset=0)
    _tar_source(tmp_path / "tar", offset=48)
    config = {
        "pq": {
            "weight": weights[0],
            "workers": workers,
            "local_dir": str(tmp_path / "parquet"),
            "data_files": ["data/train-*.parquet"],
            "image_key": "image",
        },
        "wds": {
            "weight": weights[1],
            "workers": workers,
            "local_dir": str(tmp_path / "tar"),
            "data_files": ["train-*.tar"],
            "image_key": "jpg",
        },
    }
    return stream_sources_from_config(config, shuffle_buffer)


def _build(sources, *, exclusion=None, start_state=None, batch_size=4, seed=7):
    return build_stream_mix_loader(
        sources,
        batch_size=batch_size,
        seed=seed,
        total_micro_batches_per_rank=10,
        exclusion_hashes=exclusion,
        exclusion_hashes_sha256=None,
        max_connections_per_rank=8,
        start_state=start_state,
    )


def test_quotas_fill_every_batch_and_track_the_weights_within_one_row():
    names = ("a", "b", "c")
    weights = {"a": 0.5, "b": 0.3, "c": 0.2}
    scheduler = CarryQuotaScheduler(names, weights, 7)
    for step in range(1, 200):
        quotas = scheduler.next()
        assert sum(quotas.values()) == 7 and min(quotas.values()) >= 0
        for name in names:
            assert abs(scheduler.given[name] - weights[name] * 7 * step) < 1
    resumed = CarryQuotaScheduler(names, weights, 7, dict(scheduler.given))
    assert [resumed.next() for _ in range(5)] == [scheduler.next() for _ in range(5)]


def test_category_weights_split_a_128_row_microbatch_exactly():
    names = ("imagenet", "cc12m", "places365", "idl", "websight")
    weights = dict(zip(names, (0.25, 0.25, 0.25, 0.125, 0.125), strict=False))
    assert CarryQuotaScheduler(names, weights, 128).next() == dict(
        zip(names, (32, 32, 32, 16, 16), strict=False)
    )
    totals = scheduled_totals(names, weights, 128, 25040)
    assert totals == dict(zip(names, (801280, 801280, 801280, 400640, 400640), strict=False))
    with pytest.raises(ValueError, match="at least one row"):
        CarryQuotaScheduler(("a", "b"), {"a": 1, "b": 1000}, 8)


def _save_pairs(path, pairs) -> None:
    pairs = np.asarray(list(pairs), dtype=np.uint64).reshape(-1, 2)
    np.save(path, sorted_unique_pairs(pairs[:, 0], pairs[:, 1]))


def _distance(left: tuple[int, int], right: tuple[int, int]) -> int:
    return max(bin(left[0] ^ right[0]).count("1"), bin(left[1] ^ right[1]).count("1"))


def test_hash_pairs_survive_reencoding_and_resizing_and_the_set_is_checked(tmp_path):
    image = _picture(3, size=(256, 192))
    original = dhash_pair(image)
    copies = (Image.open(io.BytesIO(_encode(image, "JPEG"))), image.resize((128, 96)))
    path = tmp_path / "hashes.npy"
    _save_pairs(path, [original])
    hashes = ExclusionHashes(path)
    for copy in copies:
        assert _distance(dhash_pair(copy), original) <= 2
        assert hashes.near(dhash_pair(copy), 2)
    horizontal, vertical = original
    assert original in hashes and (horizontal ^ 0b101, vertical) not in hashes
    assert hashes.near((horizontal ^ 0b101, vertical ^ 0b1), 2)
    # Within the radius in one hash only is not a match.
    assert not hashes.near((horizontal, vertical ^ 0b111), 2)
    assert not hashes.near((horizontal ^ 0b111, vertical), 2)
    pairs = {dhash_pair(_picture(index)) for index in range(5)}
    _save_pairs(path, pairs)
    hashes = ExclusionHashes(path)
    assert dhash_pair(_picture(2)) in hashes and len(hashes) == len(pairs)
    with pytest.raises(ValueError, match="sha256"):
        ExclusionHashes(path, "0" * 64)
    np.save(path, np.load(path)[:, ::-1].copy())
    with pytest.raises(ValueError, match="sorted"):
        ExclusionHashes(path)
    np.save(path, np.asarray([1, 2, 3], dtype=np.uint64))
    with pytest.raises(ValueError, match=r"\(2, N\)"):
        ExclusionHashes(path)


def test_multi_page_images_yield_at_most_max_frames():
    pages = [_picture(index) for index in range(3)]
    output = io.BytesIO()
    pages[0].save(output, format="TIFF", save_all=True, append_images=pages[1:])
    frames = decode_frames(output.getvalue(), max_frames=2)
    assert len(frames) == 2 and all(frame.mode == "RGB" for frame in frames)
    assert len(decode_frames(output.getvalue(), max_frames=5)) == 3
    assert len(decode_frames(_encode(_picture(1), "JPEG"), max_frames=4)) == 1


def test_list_columns_read_up_to_max_frames_pages_per_row(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "docs").mkdir()
    rows = [
        [{"bytes": _encode(_picture(3 * row + page)), "path": None} for page in range(3)]
        for row in range(4)
    ]
    pq.write_table(pa.table({"images": rows}), tmp_path / "docs" / "train-0.parquet")
    sources = stream_sources_from_config(
        {
            "docs": {
                "weight": 1,
                "workers": 1,
                "local_dir": str(tmp_path / "docs"),
                "data_files": ["train-*.parquet"],
                "image_key": "images",
                "max_frames": 2,
            }
        },
        1,
    )
    loader, *_ = _build(sources, batch_size=4)
    batch = next(iter(loader))
    assert [_red(batch, row) for row in range(4)] == [0, 1, 3, 4]


def test_sources_mix_by_weight_with_both_file_formats(tmp_path):
    loader, provenance, contract, topology = _build(_sources(tmp_path))
    batches = list(islice(loader, 6))
    for batch in batches:
        assert batch["pixel_patches"].shape == (4, 256, 768)
        assert batch["pixel_attention_mask"].any(dim=1).all()
    ids = [_red(batch, row) for batch in batches for row in range(4)]
    from_parquet = [index for index in ids if index < 48]
    assert len(from_parquet) == 18 and len(ids) - len(from_parquet) == 6
    assert provenance["sources"]["pq"]["builder"] == "parquet"
    assert provenance["sources"]["wds"]["builder"] == "webdataset"
    assert contract["expected_images_per_rank"] == {"pq": 30, "wds": 10}
    assert topology["source_workers"] == {"pq": 1, "wds": 1}
    state = json.loads(json.dumps(loader.state_dict()))
    assert state["micro_batches"] == 6
    assert state["source_rows"] == {"pq": 18, "wds": 6}
    assert state["stats"]["wds"]["images"] >= 6


def test_excluded_images_never_reach_a_batch(tmp_path):
    excluded = {dhash_pair(_picture(index)) for index in (1, 4, 50)}
    path = tmp_path / "hashes.npy"
    _save_pairs(path, excluded)
    loader, _, contract, _ = _build(_sources(tmp_path), exclusion=str(path))
    batches = list(islice(loader, 8))
    ids = {_red(batch, row) for batch in batches for row in range(4)}
    assert not ids & {1, 4, 50}
    stats = loader.state_dict()["stats"]
    assert stats["pq"]["excluded"] >= 2 and stats["wds"]["excluded"] >= 1
    assert contract["exclusion"]["count"] == len(excluded)


def test_resume_continues_each_stream_without_replaying_an_image(tmp_path):
    sources = _sources(tmp_path, workers=2, shuffle_buffer=4)
    reference, _, _, topology = _build(sources)
    stream = iter(reference)
    before = [next(stream) for _ in range(3)]
    state = json.loads(json.dumps(reference.state_dict()))
    after = [next(stream) for _ in range(3)]

    resumed, _, _, resumed_topology = _build(sources, start_state=state)
    assert resumed_topology == topology
    resumed_batches = list(islice(resumed, 3))
    seen = {_red(batch, row) for batch in before for row in range(4)}
    resumed_ids = [_red(batch, row) for batch in resumed_batches for row in range(4)]
    # Each worker reads one 24-image file and is still in its first pass, so no image
    # shown before the checkpoint comes back.
    assert len(seen) == 12 and not seen & set(resumed_ids)
    assert resumed.state_dict()["source_rows"] == {"pq": 18, "wds": 6}
    assert len(after) == 3


def test_resume_is_exact_without_shuffle_buffers_at_batch_boundaries(tmp_path):
    sources = _sources(tmp_path, weights=(1, 1), shuffle_buffer=1)
    reference, *_ = _build(sources, batch_size=4)
    stream = iter(reference)
    for _ in range(2):
        next(stream)
    state = json.loads(json.dumps(reference.state_dict()))
    expected = [next(stream) for _ in range(2)]
    resumed, *_ = _build(sources, batch_size=4, start_state=state)
    # Two sources of weight 1 and source batches of 4 rows: every second microbatch ends
    # a source batch, so this checkpoint drops nothing and the continuation is exact.
    for left, right in zip(expected, islice(resumed, 2), strict=False):
        for name in _FIELDS:
            assert torch.equal(left[name], right[name])


def test_map_style_source_resumes_exactly():
    rows = [
        {
            "pixel_patches": torch.full((256, 768), float(index)),
            "teacher_patches": torch.zeros(256, 768),
            "pixel_attention_mask": torch.ones(256, dtype=torch.bool),
            "spatial_shapes": torch.tensor([16, 16]),
            "mrope_coords": torch.zeros(256, 3, dtype=torch.long),
        }
        for index in range(10)
    ]
    loader = ResumableMapLoader(rows, batch_size=3, num_workers=0, seed=5, rank=0, world_size=1)
    stream = iter(loader)
    state = [next(stream) for _ in range(5)][-1]["_stream"]["state"]
    expected = [next(stream)["pixel_patches"][:, 0, 0] for _ in range(4)]
    resumed = ResumableMapLoader(
        rows, batch_size=3, num_workers=0, seed=5, rank=0, world_size=1, start_state=state
    )
    got = [batch["pixel_patches"][:, 0, 0] for batch in islice(resumed, 4)]
    assert all(torch.equal(left, right) for left, right in zip(expected, got, strict=False))


def test_state_callback_round_trips_through_the_checkpoint(tmp_path):
    loader, _, _, topology = _build(_sources(tmp_path / "data"))
    list(islice(loader, 2))

    class Args:
        output_dir = str(tmp_path / "run")
        process_index = 0

    class State:
        global_step = 1

    HFStreamStateCallback(loader, topology).on_save(Args(), State(), None)
    payload = load_stream_state(str(tmp_path / "run" / "checkpoint-1"), 0)
    assert payload["topology"] == topology
    assert payload["loader_state"]["micro_batches"] == 2
    with pytest.raises(FileNotFoundError):
        load_stream_state(str(tmp_path / "run" / "checkpoint-1"), 1)


def test_source_configuration_is_validated(tmp_path):
    with pytest.raises(ValueError, match="pin a revision"):
        stream_sources_from_config(
            {"a": {"weight": 1, "workers": 1, "repo": "org/data", "data_files": ["*.tar"]}}, 10
        )
    with pytest.raises(ValueError, match="at least one worker"):
        stream_sources_from_config(
            {"a": {"weight": 1, "workers": 0, "local_dir": "/x", "data_files": ["*.tar"]}}, 10
        )
    sources = _sources(tmp_path, workers=5)
    with pytest.raises(ValueError, match="max_stream_connections_per_rank"):
        _build(sources)
