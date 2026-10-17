"""WDS (prepared CrudeWebdataset) cooker + loader-branch tests.

The headline feature reads image bytes from the IN-tar sample fields (not
media_root.get(path)). These tests exercise the cooker on a synthetic crude
sample (hermetic) and, when a tokenizer is cached, the full encode_sample path
(cook -> decode -> tokenize) so the WDS branch is shown to yield decoded
image+text samples.
"""

import io
import json

import pytest

torch = pytest.importorskip("torch")
PIL_Image = pytest.importorskip("PIL.Image")

try:
    from vlm.data.data_arguments import DataArguments
    from vlm.data.energon_dataset import MMChatRawSample
    from vlm.data.energon_wds import (
        WDSChatTaskEncoder,
        cook_mm_chat_wds,
        manifest_shard_layout,
        resolve_wds_path,
        wds_dataset_provenance,
    )
    from vlm.models.image_processing_raw import RawImageProcessor
except ModuleNotFoundError as e:  # pragma: no cover - slim envs
    pytest.skip(f"vlm package not importable here: {e}", allow_module_level=True)


def _jpeg_bytes(size=(64, 48), color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    PIL_Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _crude_sample(rec: dict, fields: dict) -> dict:
    """A raw CrudeWebdataset sample dict as energon hands a cooker: the basic
    Sample keys + the in-tar member fields (json + image bytes)."""
    base = {
        "__key__": "shard0/sample0",
        "__restore_key__": (),
        "__subflavors__": {},
    }
    base["json"] = json.dumps(rec).encode()
    base.update(fields)
    return base


# ---------------------------------------------------------------------------
# Cooker (hermetic): in-tar bytes -> MMChatRawSample with decodable images.
# ---------------------------------------------------------------------------


def test_cooker_reads_in_tar_image_by_basename():
    img = _jpeg_bytes()
    rec = {
        "id": "x",
        "source": "bee_stage2",
        "messages": [
            {"role": "user", "content": [{"type": "image", "path": "imgs/abc_img0.jpg"}]},
            {"role": "assistant", "content": "a red rectangle"},
        ],
    }
    sample = _crude_sample(rec, {"abc_img0.jpg": img})
    out = cook_mm_chat_wds(sample)
    assert isinstance(out, MMChatRawSample)
    assert out.image_bytes == [img]
    assert out.source == "bee_stage2"
    assert out.messages == rec["messages"]
    # the bytes are a real, decodable image
    im = PIL_Image.open(io.BytesIO(out.image_bytes[0]))
    im.load()
    assert im.size == (64, 48)


def test_cooker_json_can_be_str_or_bytes():
    img = _jpeg_bytes()
    rec = {"messages": [{"role": "user", "content": [{"type": "image", "path": "a.jpg"}]}]}
    s = _crude_sample(rec, {"a.jpg": img})
    s["json"] = json.dumps(rec)  # str, not bytes
    out = cook_mm_chat_wds(s)
    assert out.image_bytes == [img]


def test_cooker_converts_encoder_recap_record_to_caption_pair():
    img = _jpeg_bytes()
    rec = {
        "key": "000000000001",
        "caption": "short legacy caption",
        "dense_caption": "older dense caption",
        "gpt_caption": "The cleaned, detailed visual caption used for SFT.",
        "gpt_usable": True,
    }
    out = cook_mm_chat_wds(_crude_sample(rec, {"000000000001.jpg": img}))
    assert out.image_bytes == [img]
    assert out.source == "encoder-recap-clean-v1"
    assert out.messages == [
        {
            "role": "user",
            "content": [{"type": "image", "path": "000000000001.jpg"}],
        },
        {
            "role": "assistant",
            "content": "The cleaned, detailed visual caption used for SFT.",
        },
    ]


@pytest.mark.parametrize(
    "key,source_field,skipped",
    [
        ("000006849332", None, True),  # CAPEval SO097 shark
        ("000003765927", None, True),  # CAPEval PA035 SpongeBob grid
        ("shard0/000006809731", None, True),  # PA035 again, shard-prefixed key
        ("000006849333", None, False),
        ("000006849332", "another-corpus", False),
    ],
)
def test_eval_contaminated_recap_records_are_skipped(key, source_field, skipped):
    from megatron.energon import SkipSample

    from vlm.data.energon_dataset import skip_eval_contaminated

    rec = {"key": key, "gpt_caption": "A great white shark swims past a school of fish."}
    if source_field is not None:
        rec["source"] = source_field
    sample = _crude_sample(rec, {"img.jpg": _jpeg_bytes()})
    sample["__key__"] = key
    cooked = cook_mm_chat_wds(sample)
    if skipped:
        with pytest.raises(SkipSample, match="evaluation-contaminated"):
            skip_eval_contaminated(cooked)
    else:
        skip_eval_contaminated(cooked)


def test_cooker_accepts_suffix_only_crude_fields_from_energon():
    img = _jpeg_bytes()
    sample = _crude_sample({"gpt_caption": "A real remote-layout caption."}, {"jpg": img})
    out = cook_mm_chat_wds(sample)
    assert out.image_bytes == [img]
    assert out.messages[0]["content"] == [{"type": "image", "path": "jpg"}]
    assert out.messages[1]["content"] == "A real remote-layout caption."


def test_cooker_uses_txt_not_metadata_caption_and_preserves_recaps():
    img = _jpeg_bytes()
    sample = _crude_sample(
        {"caption": "metadata is not the target"},
        {"jpg": img, "txt": "  A café beside a red bus.\n".encode()},
    )
    out = cook_mm_chat_wds(sample)
    assert out.image_bytes == [img]
    assert out.source == "wds-txt"
    assert out.messages[1]["content"] == "A café beside a red bus."
    sample["json"] = json.dumps({"gpt_caption": "Existing recap wins."}).encode()
    assert cook_mm_chat_wds(sample).messages[1]["content"] == "Existing recap wins."


@pytest.mark.parametrize("caption", [b" \n", b"\xff", None])
def test_cooker_rejects_invalid_txt_targets(caption):
    sample = _crude_sample({}, {"jpg": _jpeg_bytes(), "txt": caption})
    with pytest.raises(ValueError):
        cook_mm_chat_wds(sample)


def test_cooker_recap_requires_one_image_and_caption():
    with pytest.raises(ValueError, match="usable gpt_caption"):
        cook_mm_chat_wds(_crude_sample({"caption": "legacy only"}, {"a.jpg": _jpeg_bytes()}))
    with pytest.raises(ValueError, match="exactly one"):
        cook_mm_chat_wds(
            _crude_sample(
                {"gpt_caption": "caption"},
                {"a.jpg": _jpeg_bytes(), "b.jpg": _jpeg_bytes()},
            )
        )


def test_cooker_positional_fallback_for_mismatched_field_names():
    a, b = _jpeg_bytes(color=(10, 10, 200)), _jpeg_bytes(color=(10, 200, 10))
    rec = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": "first.jpg"},
                    {"type": "image", "path": "second.jpg"},
                ],
            }
        ]
    }
    # in-tar field names do NOT match the json path basenames -> positional
    sample = _crude_sample(rec, {"0001.aaa_img0.jpg": a, "0001.bbb_img1.jpg": b})
    out = cook_mm_chat_wds(sample)
    assert out.image_bytes == [a, b]  # assigned in field-sorted order


def test_cooker_text_only_no_images():
    rec = {
        "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    }
    out = cook_mm_chat_wds(_crude_sample(rec, {}))
    assert out.image_bytes == []


def test_cooker_two_pass_avoids_duplicate_byte_assignment():
    # Mixed naming: item2 names field "a.jpg" by basename; item1's path matches
    # no field. A single positional pass would hand "a.jpg" to item1 (fallback)
    # AND to item2 (basename) -> [a, a], silently dropping b.jpg. Two-pass binds
    # item2's explicit match first, so item1 falls back to the still-unused b.jpg.
    img_a = _jpeg_bytes(color=(10, 10, 200))
    img_b = _jpeg_bytes(color=(10, 200, 10))
    rec = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": "unknown.jpg"},
                    {"type": "image", "path": "a.jpg"},
                ],
            }
        ]
    }
    sample = _crude_sample(rec, {"a.jpg": img_a, "b.jpg": img_b})
    out = cook_mm_chat_wds(sample)
    assert out.image_bytes == [img_b, img_a]  # item1->b.jpg, item2->a.jpg
    assert len(set(out.image_bytes)) == 2  # each in-tar image used exactly once


def test_cooker_fails_loud_on_audio_item():
    # Prepared WDS carries no in-tar audio; an audio content item would emit an
    # <audio> placeholder with no backing feature -> mis-splice. Fail loud.
    rec = {
        "messages": [
            {"role": "user", "content": [{"type": "audio", "path": "a.wav"}]},
            {"role": "assistant", "content": "ok"},
        ]
    }
    with pytest.raises(ValueError, match="audio"):
        cook_mm_chat_wds(_crude_sample(rec, {}))


def test_resolve_wds_path():
    assert resolve_wds_path("msc://azure/data/x/y") == "msc://azure/data/x/y"
    # an ABSOLUTE local path (a pre-staged copy on /gscratch or /scr) is verbatim
    # -- energon's EPath wants a bare path, not a file:// URL, and it must NOT be
    # mis-resolved through MSC into a container-relative msc:// URL.
    assert (
        resolve_wds_path("/gscratch/scrubbed/leoym/encabl-data")
        == "/gscratch/scrubbed/leoym/encabl-data"
    )
    # container-relative -> resolved through the MSC default profile/container
    assert resolve_wds_path("yiming/bee_stage2/train-wds").startswith("msc://")
    assert resolve_wds_path("yiming/bee_stage2/train-wds").endswith("yiming/bee_stage2/train-wds")


def test_manifest_shard_layout(tmp_path):
    root = tmp_path / "recap"
    (root / "manifests" / "shards").mkdir(parents=True)
    (root / "shards").mkdir()
    (root / "manifests" / "pipeline-state.json").write_text(
        json.dumps(
            {
                "filter_version": "recap-v1",
                "published_sample_count": 23,
                "next_shard_index": 3,
            }
        )
    )
    (root / "manifests" / "shards" / "recap-v1-000000.tar.manifest.json").write_text(
        json.dumps({"sample_count": 10})
    )
    for index, count in enumerate([10, 10, 3]):
        (root / "shards" / f"recap-v1-{index:06d}.tar.idx").write_bytes(b"\0" * ((count + 1) * 8))

    layout = manifest_shard_layout(str(root))
    assert layout is not None
    shard_root, shards = layout
    assert str(shard_root).endswith("/recap/shards")
    assert [shard.count for shard in shards] == [10, 10, 3]
    assert [shard.name for shard in shards] == [
        "recap-v1-000000.tar",
        "recap-v1-000001.tar",
        "recap-v1-000002.tar",
    ]

    # A stale or missing index anywhere in the publication is rejected, not
    # only on the last shard.
    (root / "shards" / "recap-v1-000001.tar.idx").write_bytes(b"\0" * (5 * 8))
    with pytest.raises(ValueError, match="recap-v1-000001.tar.idx has 40 bytes"):
        manifest_shard_layout(str(root))
    (root / "shards" / "recap-v1-000001.tar.idx").unlink()
    with pytest.raises(ValueError, match="1 of 3 shard indexes"):
        manifest_shard_layout(str(root))


def test_wds_dataset_provenance_hashes_publication_contract(tmp_path):
    root = tmp_path / "recap"
    (root / "manifests" / "shards").mkdir(parents=True)
    (root / ".nv-meta").mkdir()
    state = {
        "filter_version": "recap-v1",
        "published_sample_count": 23,
        "next_shard_index": 3,
    }
    (root / "manifests" / "pipeline-state.json").write_text(json.dumps(state))
    (root / "manifests" / "shards" / "recap-v1-000000.tar.manifest.json").write_text(
        json.dumps({"sample_count": 10})
    )
    (root / "manifests" / "shards" / "recap-v1-000002.tar.manifest.json").write_text(
        json.dumps({"sample_count": 3})
    )
    (root / ".nv-meta" / ".info.json").write_text(
        json.dumps({"shard_counts": {"a.tar": 10, "b.tar": 10, "c.tar": 3}})
    )
    (root / ".nv-meta" / "split.yaml").write_text("split_parts: {train: [a.tar]}\n")
    provenance = wds_dataset_provenance(str(root))
    assert provenance["resolved_path"] == str(root)
    assert provenance["filter_version"] == "recap-v1"
    assert provenance["published_sample_count"] == 23
    assert provenance["shard_count"] == 3
    assert all(len(value) == 64 for key, value in provenance.items() if key.endswith("_sha256"))


def test_wds_dataset_provenance_accepts_downloaded_manifest_layout(tmp_path):
    root = tmp_path / "recap"
    manifests = root / "manifests" / "shards"
    manifests.mkdir(parents=True)
    state = {
        "filter_version": "recap-v1",
        "published_sample_count": 23,
        "next_shard_index": 3,
    }
    (root / "manifests" / "pipeline-state.json").write_text(json.dumps(state))
    for index, count in enumerate((10, 10, 3)):
        (manifests / f"recap-v1-{index:06d}.tar.manifest.json").write_text(
            json.dumps({"sample_count": count})
        )

    provenance = wds_dataset_provenance(str(root))

    assert provenance["layout"] == "manifest_indexed"
    assert provenance["published_sample_count"] == 23
    assert provenance["shard_count"] == 3
    assert "nv_meta_info_sha256" not in provenance
    assert len(provenance["first_shard_manifest_sha256"]) == 64
    assert len(provenance["last_shard_manifest_sha256"]) == 64


_NO_AZURE_SCRIPT = """
import json, os, sys
from pathlib import Path

root = Path(sys.argv[1])
(root / "manifests" / "shards").mkdir(parents=True)
(root / "manifests" / "pipeline-state.json").write_text(
    json.dumps({"filter_version": "v1", "published_sample_count": 4, "next_shard_index": 1})
)
(root / "manifests" / "shards" / "v1-000000.tar.manifest.json").write_text(
    json.dumps({"sample_count": 4})
)
import vlm
from vlm.data import energon_dataset
from vlm.data.energon_wds import wds_dataset_provenance

assert vlm.__file__.startswith(sys.argv[2]), vlm.__file__
print("shards", wds_dataset_provenance(str(root))["shard_count"])
try:
    energon_dataset._require_credentials()
except RuntimeError:
    print("streaming refused")
print("endpoint", os.environ["AZURE_BLOB_ENDPOINT"])
"""


@pytest.mark.parametrize("sas", [None, "https://acct.blob.core.windows.net/?sv=1&sig=x"])
def test_local_wds_needs_no_azure_variables(tmp_path, sas):
    """A fresh checkout with no AZURE_SAS_TOKEN and no .env (an external runner whose
    W&B logs offline, so no launcher loaded the secrets) crashed on its first local
    dataset read: msc_config.yaml interpolates ${AZURE_BLOB_ENDPOINT} for every path.
    A source copy outside the repo keeps the repo's .env out of reach."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    src = tmp_path / "checkout" / "src"
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "src" / "vlm",
        src / "vlm",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (tmp_path / "home").mkdir()
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "home"), "PYTHONPATH": str(src)}
    if sas:
        env["AZURE_SAS_TOKEN"] = sas
    result = subprocess.run(
        [sys.executable, "-c", _NO_AZURE_SCRIPT, str(tmp_path / "data"), str(src)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    lines = result.stdout.splitlines()
    assert "shards 1" in lines
    if sas:  # a SAS token still configures Azure streaming, as on Tillicum
        assert "streaming refused" not in lines
        assert "endpoint https://acct.blob.core.windows.net" in lines
    else:  # placeholders let local paths parse but never pass for credentials
        assert "streaming refused" in lines


def test_build_loader_errors_when_no_source_configured():
    # type=energon but NEITHER dataset.wds_path NOR dataset.folders set -> a clear
    # config error, not the opaque `for f in None` TypeError from the jsonl path.
    from vlm.config import DatasetConfig
    from vlm.data.energon_dataset import _streaming_import_error, build_energon_train_loader

    if _streaming_import_error is not None:  # pragma: no cover - slim env
        pytest.skip(f"streaming deps unavailable: {_streaming_import_error}")
    ds = DatasetConfig(type="energon")  # neither wds_path nor folders
    with pytest.raises(ValueError, match="No dataset source"):
        build_energon_train_loader(ds, None, None, None)


# ---------------------------------------------------------------------------
# Full encode path (needs the cached tokenizer) — the WDS branch yields a
# decoded image entry + tokenized text with an image sentinel.
# ---------------------------------------------------------------------------


def _encoder():
    try:
        from transformers import AutoTokenizer

        from vlm.models import VLMProcessor
        from vlm.utils import conversation as conversation_lib
    except Exception as e:  # pragma: no cover
        pytest.skip(f"transformers/VLMProcessor unavailable: {e}")
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as e:  # pragma: no cover - no HF cache
        pytest.skip(f"Qwen3 tokenizer unavailable: {e}")
    # bee_stage2 caption pretraining runs the 2-turn `plain` template (the WDS
    # path always selects a template version, exactly as real training does).
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    ip = RawImageProcessor(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280)
    proc = VLMProcessor(image_processor=ip, tokenizer=tok)
    data_args = DataArguments(is_multimodal=True)
    return WDSChatTaskEncoder(proc, data_args)


def test_wds_encode_yields_decoded_image_and_sentinel():
    te = _encoder()
    rec = {
        "messages": [
            {"role": "user", "content": [{"type": "image", "path": "a.jpg"}]},
            {"role": "assistant", "content": "a red rectangle"},
        ]
    }
    cooked = cook_mm_chat_wds(_crude_sample(rec, {"a.jpg": _jpeg_bytes()}))
    dd = te.encode_sample(cooked)
    # exactly one image sentinel in the tokenized ids
    assert int((dd["input_ids"] == te.data_args.image_token_index).sum()) == 1
    # one decoded encoder-free raw-patch entry (4-tuple, modality "image")
    assert len(dd["image"]) == 1
    patches, positions, _size, modality = dd["image"][0]
    assert modality == "image"
    assert patches.ndim == 2 and patches.shape[1] == 6912  # (48px patch)^2 * 3
    assert positions.shape[0] == patches.shape[0]


# ---------------------------------------------------------------------------
# Resuming loader state saved before 7ae2b2e resized the overflow buckets
# (audit 3, section 3.4).
# ---------------------------------------------------------------------------


def _write_manifest_publication(root, shard_sizes, words_range):
    import random
    import tarfile

    (root / "manifests" / "shards").mkdir(parents=True)
    (root / "shards").mkdir()
    rng = random.Random(0)
    vocabulary = "a red cat sits on the mat near a blue box with green trees under a sky".split()
    for index, count in enumerate(shard_sizes):
        offsets = []
        with tarfile.open(root / "shards" / f"recap-v1-{index:06d}.tar", "w") as tar:
            for row in range(count):
                key = f"{index:04d}{row:06d}"
                caption = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(*words_range)))
                members = {
                    f"{key}.json": json.dumps({"gpt_caption": caption, "source": "test"}).encode(),
                    f"{key}.jpg": _jpeg_bytes((rng.randint(16, 40), rng.randint(16, 40))),
                }
                offsets.append(tar.offset)
                for name, payload in members.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))
            offsets.append(tar.offset)
        (root / "shards" / f"recap-v1-{index:06d}.tar.idx").write_bytes(
            b"".join(offset.to_bytes(8, "little") for offset in offsets)
        )
        (root / "manifests" / "shards" / f"recap-v1-{index:06d}.tar.manifest.json").write_text(
            json.dumps({"sample_count": count})
        )
    (root / "manifests" / "pipeline-state.json").write_text(
        json.dumps(
            {
                "filter_version": "recap-v1",
                "published_sample_count": sum(shard_sizes),
                "next_shard_index": len(shard_sizes),
            }
        )
    )


def _pre_7ae2b2e_criterion(self, sample):
    """Verbatim body of VLMBucketedChatTaskEncoder.batch_group_criterion at 7ae2b2e^."""
    import bisect

    from vlm.data.energon_dataset import effective_sample_length

    eff = effective_sample_length(sample, self.data_args)
    key = bisect.bisect_left(self.length_buckets, eff)
    if self.batch_token_budget is None:
        return key, None
    edge = self.length_buckets[min(key, len(self.length_buckets) - 1)]
    return key, max(1, self.batch_token_budget // edge)


def test_pre_7ae2b2e_bucket_state_restores_without_losing_samples(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from megatron.energon import WorkerConfig, get_savable_loader
    from megatron.energon.metadataset.loader_interface import LoadedDataset

    from vlm.data.energon_dataset import VLMBucketedChatTaskEncoder, expose_bucket_batch_sizes
    from vlm.data.energon_wds import ManifestCrudeWebdataset, WDSBucketedChatTaskEncoder
    from vlm.train.vlm_trainer import restore_energon_state

    tokenizer = _encoder().tokenizer
    from vlm.models import VLMProcessor

    image_processor = RawImageProcessor(patch_size=16, pooling_kernel_size=1, max_soft_tokens=16)
    processor = VLMProcessor(image_processor=image_processor, tokenizer=tokenizer)
    root = tmp_path / "recap"
    _write_manifest_publication(root, (30, 30), words_range=(3, 140))
    layout = manifest_shard_layout(str(root))
    assert layout is not None
    shard_root, shards = layout
    edges, budget = [64, 128], 512

    class IdTrackingEncoder(WDSBucketedChatTaskEncoder):
        def batch(self, samples):
            out = super().batch(samples)
            out["test_ids"] = [sample["id"] for sample in samples]
            return out

    def build_loader():
        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)
        encoder = IdTrackingEncoder(
            processor, DataArguments(is_multimodal=True), edges, batch_token_budget=budget
        )
        factory = ManifestCrudeWebdataset(
            shard_root, shards, worker_config=worker_config, max_samples_per_sequence=10
        )
        dataset = encoder.build_train_datasets(
            datasets=[LoadedDataset(dataset=factory)],
            worker_config=worker_config,
            batch_size=None,
            shuffle_buffer_size=4,
            repeat=False,
        )
        return expose_bucket_batch_sizes(get_savable_loader(dataset), encoder)

    def overflow_rows(state):
        found = []

        def walk(node):
            if isinstance(node, dict):
                if "buckets" in node and len(edges) in node["buckets"]:
                    found.append(len(node["buckets"][len(edges)]["samples"]["_restore_keys"]))
                for value in node.values():
                    walk(value)
            elif isinstance(node, list | tuple):
                for value in node:
                    walk(value)

        walk(state.worker_states[0])
        return sum(found)

    # Energon resolves the criterion by qualified name, so give the old body the real one.
    current = VLMBucketedChatTaskEncoder.batch_group_criterion
    for attribute in ("__name__", "__qualname__", "__module__"):
        monkeypatch.setattr(_pre_7ae2b2e_criterion, attribute, getattr(current, attribute))

    # Old code: stream until the single overflow bucket buffers a sample, then save.
    with monkeypatch.context() as patch:
        patch.setattr(VLMBucketedChatTaskEncoder, "batch_group_criterion", _pre_7ae2b2e_criterion)
        loader = build_loader()
        before, saved = [], None
        for batch in loader:
            before += batch["test_ids"]
            state = loader.save_state_rank()
            if overflow_rows(state):
                saved = state
                break
    assert saved is not None, "fixture never filled the overflow bucket"
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    payload = {"loader_state": saved, "world_size": 1, "num_workers": 0}
    torch.save(payload, checkpoint / "energon_state_rank0.pt")

    # Current criterion without the migration: energon asserts on the stale size.
    unmigrated = build_loader()
    unmigrated.restore_state_rank(
        torch.load(checkpoint / "energon_state_rank0.pt", weights_only=False)["loader_state"]
    )
    with pytest.raises(AssertionError, match="Got different batch size for group 2"):
        for _ in unmigrated:
            pass

    resumed = build_loader()
    args = SimpleNamespace(process_index=0, world_size=1)
    restore_energon_state(resumed, str(checkpoint), args, 0)
    after = []
    for batch in resumed:
        after += batch["test_ids"]
        rows = len(batch["test_ids"])
        assert rows >= 1
    every = sorted(f"{index:04d}{row:06d}" for index in range(2) for row in range(30))
    emitted = before + after
    assert sorted(key.rsplit("/", 1)[-1] for key in emitted) == every


def test_stream_seed_offset_reseeds_energon_and_zero_keeps_the_old_order():
    from types import SimpleNamespace

    from vlm.data.energon_dataset import stream_worker_config

    assert stream_worker_config(SimpleNamespace(num_workers=2)).seed_offset == 0
    config = stream_worker_config(SimpleNamespace(num_workers=2, stream_seed_offset=1))
    assert config.seed_offset == 1 and config.num_workers == 2
