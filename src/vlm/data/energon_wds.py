"""Prepared-WebDataset (energon `CrudeWebdataset`) streaming for the unified
VLM — the in-tar image layout, alongside the loose-file jsonl layout in
``energon_dataset.py``.

Two layouts exist on the blob:

* **jsonl-loose** (``dataset.folders``): one ``train.jsonl`` per folder + loose
  media files; the cooker (``cook_mm_chat``) fetches each image with one Azure
  GET via ``media_root.get(path)``.
* **prepared CrudeWebdataset** (``dataset.wds_path``, this module): the output of
  ``energon prepare`` — ``{00000..NNNNN}.tar`` shards (image bytes bundled IN the
  tar) + a ``.nv-meta/`` dir (``dataset.yaml`` with ``__class__:
  CrudeWebdataset``, ``split.yaml``, ``index.sqlite`` …). One sequential GET
  streams ~10k samples, so there is no per-image round-trip and far fewer
  fat-tail stragglers (data/datapipe-rootcause-m6). The cold shuffle-buffer fill
  itself remains (~111 s for bee_stage2/train-wds, vs ~90 s on the loose path),
  covered by the raised ``watchdog_initial_timeout_seconds`` (see
  ``build_energon_train_loader``).

The only structural difference is the cooker: a prepared CrudeWebdataset hands
the cooker a raw sample dict whose fields ARE the in-tar members
(``{__key__, __shard__, '<hash>_img0.jpg': <bytes>, 'json': <bytes>, …}``) — no
``media_root``, no ``crude_type`` subflavor. ``cook_mm_chat_wds`` reads the image
bytes out of those fields; everything downstream (``encode_sample``, the
collator, bucketing, BREEN query injection, savable resume, the model contract)
is shared verbatim with the jsonl path by subclassing the ``energon_dataset``
task encoders and overriding only ``cookers``.

Wired by ``build_energon_train_loader`` when ``dataset.wds_path`` is set.
"""

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from .data_arguments import DataArguments

# Reuse the guarded energon imports + the shared task encoders / helpers from the
# jsonl module. energon_dataset imports THIS module lazily (inside
# build_energon_train_loader), so importing it here at module load is acyclic.
from .energon_dataset import (
    Cooker,
    MMChatRawSample,
    VisionDistillTaskEncoder,
    VLMBucketedChatTaskEncoder,
    VLMChatTaskEncoder,
    VLMGenTaskEncoder,
    WorkerConfig,
    _check_distributed_consistency,
    _require_credentials,
    _streaming_import_error,
    basic_sample_keys,
    expose_bucket_batch_sizes,
    get_savable_loader,
    get_train_dataset,
    remote_url,
    stateless,
)

# The type checker follows the real-import branch, like energon_dataset's guard.
if TYPE_CHECKING:
    from megatron.energon import (  # pyright: ignore[reportMissingImports]
        CrudeWebdataset,
    )
    from megatron.energon.epathlib import (  # pyright: ignore[reportMissingImports]
        EPath,
    )
    from megatron.energon.flavors.webdataset.structs import (  # pyright: ignore[reportMissingImports]
        ShardInfo,
    )
    from megatron.energon.metadataset.loader_interface import (  # pyright: ignore[reportMissingImports]
        LoadedDataset,
    )
elif _streaming_import_error is None:
    from megatron.energon import CrudeWebdataset
    from megatron.energon.epathlib import EPath
    from megatron.energon.flavors.webdataset.structs import ShardInfo
    from megatron.energon.metadataset.loader_interface import LoadedDataset
else:  # pragma: no cover - the public builder raises before using these stand-ins
    CrudeWebdataset = object
    EPath = ShardInfo = LoadedDataset = object

log: logging.Logger = logging.getLogger(name=__name__)

#: Tar-member extensions energon hands the cooker as raw image bytes. Depending
#: on how the crude factory is constructed, keys are either the full member name
#: (``0001.jpg``) or only its suffix (``jpg``).
_IMG_EXTS = ("jpg", "jpeg", "png", "webp", "bmp", "gif")


def _is_image_field(field: Any) -> bool:
    if not isinstance(field, str):
        return False
    lower = field.lower()
    return lower in _IMG_EXTS or lower.rsplit(".", 1)[-1] in _IMG_EXTS


def _recap_messages(rec: dict, media_fields: list[str]) -> list[dict]:
    """Return chat messages for either native message records or encoder-recap.

    ``yiming/encoder-recap-clean-v1`` stores one image plus several caption
    variants directly in each JSON member rather than under ``messages``. Its
    cleaned GPT recaption is the SFT target. Convert that record at the cooker
    boundary so the existing image decode, caption preprocessing, bucketing,
    and model contract remain shared with every other WDS dataset.
    """
    messages = rec.get("messages")
    if isinstance(messages, list):
        return messages

    caption = rec.get("gpt_caption")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("WDS record has neither messages nor a usable gpt_caption")
    if len(media_fields) != 1:
        raise ValueError(
            "encoder-recap record must carry exactly one in-tar image, got "
            f"{len(media_fields)} fields: {media_fields}"
        )
    return [
        {
            "role": "user",
            "content": [{"type": "image", "path": media_fields[0]}],
        },
        {"role": "assistant", "content": caption.strip()},
    ]


@stateless  # pyright: ignore[reportUntypedFunctionDecorator]
def cook_mm_chat_wds(sample: dict) -> MMChatRawSample:
    """Cook a prepared CrudeWebdataset sample into the SAME ``MMChatRawSample``
    the jsonl cooker emits — but read image bytes from the in-tar sample fields
    instead of ``media_root.get(path)`` (which a prepared WDS has no metadataset
    aux for). Stateless (energon asserts cookers are stateless)."""
    rec = sample["json"]
    if isinstance(rec, bytes | bytearray):
        rec = json.loads(bytes(rec))
    elif isinstance(rec, str):
        rec = json.loads(rec)

    # Standard image-caption WDS (e.g. CC12M) stores the target in .txt.
    # Existing messages/recaption records keep their original precedence.
    if "messages" not in rec and "gpt_caption" not in rec and "txt" in sample:
        caption = sample["txt"]
        if isinstance(caption, bytes | bytearray):
            caption = bytes(caption).decode("utf-8")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("WDS txt caption must be non-empty UTF-8 text")
        rec = {**rec, "gpt_caption": caption, "source": rec.get("source") or "wds-txt"}

    # In-tar media fields (everything energon decoded as raw image bytes), in a
    # deterministic order so multi-image positional fallback is stable.
    media_fields = sorted(k for k in sample if _is_image_field(k))
    media_set = set(media_fields)
    messages = _recap_messages(rec, media_fields)

    # Collect image items in placeholder order; fail loud on audio. A prepared
    # WDS sample carries NO in-tar audio bytes, so an audio content item would
    # still emit an <audio> placeholder downstream with no backing feature and
    # silently mis-splice the batch — surface it instead of dropping it.
    image_bases: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue  # plain-string content => text-only message
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "audio":
                raise ValueError(
                    f"WDS sample {sample.get('__key__')!r} carries an 'audio' "
                    "content item, but prepared-WebDataset audio is unsupported "
                    "(no in-tar audio bytes) — it would emit an <audio> "
                    "placeholder with no backing feature and mis-splice the "
                    "batch. Use the jsonl-loose layout for audio data."
                )
            if itype == "image":
                image_bases.append(str(item.get("path", "")).split("/")[-1])

    # Two-pass field assignment: bind every explicit basename match FIRST
    # (marking those fields used), then positional-fallback the still-unmatched
    # items over the still-unused fields. A single pass can let a positional
    # fallback consume a field that a later item names by basename, duplicating
    # one image's bytes and dropping another in mixed-naming multi-image samples.
    assigned: list[str | None] = [None] * len(image_bases)
    used: set[str] = set()
    for i, base in enumerate(image_bases):
        if base in media_set and base not in used:  # tar field == path basename
            assigned[i] = base
            used.add(base)
    fallback = [f for f in media_fields if f not in used]
    fi = 0
    for i, base in enumerate(image_bases):
        if assigned[i] is not None:
            continue
        if fi >= len(fallback):
            raise ValueError(
                f"WDS sample {sample.get('__key__')!r} declares an image item "
                f"({base!r}) with no matching in-tar field "
                f"(available: {media_fields})"
            )
        assigned[i] = fallback[fi]
        used.add(fallback[fi])
        fi += 1

    image_bytes: list[bytes] = [sample[f] for f in assigned]

    return MMChatRawSample(
        **basic_sample_keys(sample),
        messages=messages,
        image_bytes=image_bytes,
        audio_bytes=[],  # prepared WDS bee_stage2 carries no in-tar audio
        source=rec.get("source") or ("encoder-recap-clean-v1" if "gpt_caption" in rec else None),
    )


# The prepared shards carry NO `crude_type` subflavor, so register the cooker
# with no subflavor gate (unlike the jsonl `has_subflavors=...` gate). Only the
# `cookers` attribute differs from the jsonl encoders — encode_sample / batch /
# bucketing / query injection are inherited unchanged.
class WDSChatTaskEncoder(VLMChatTaskEncoder):  # pyright: ignore[reportUntypedBaseClass]
    cookers = [Cooker(cook_mm_chat_wds)]


class WDSBucketedChatTaskEncoder(VLMBucketedChatTaskEncoder):  # pyright: ignore[reportUntypedBaseClass]
    cookers = [Cooker(cook_mm_chat_wds)]


class WDSGenTaskEncoder(VLMGenTaskEncoder):  # pyright: ignore[reportUntypedBaseClass]
    cookers = [Cooker(cook_mm_chat_wds)]


class WDSVisionDistillTaskEncoder(VisionDistillTaskEncoder):  # pyright: ignore[reportUntypedBaseClass]
    cookers = [Cooker(cook_mm_chat_wds)]


def _identity_crude_sample(sample: dict) -> dict:
    """CrudeWebdataset's identity loader, kept module-level for worker safety."""
    return {
        "__key__": sample["__key__"],
        **sample,
        "__restore_key__": sample["__restore_key__"],
        "__subflavors__": {},
        "__sources__": sample["__sources__"],
    }


def _accept_all_parts(_part: str) -> bool:
    return True


class ManifestCrudeWebdataset(CrudeWebdataset):  # pyright: ignore[reportUntypedBaseClass]
    """Crude WDS factory for an already-indexed shard directory without .nv-meta.

    Encoder-recap already ships valid energon ``.tar.idx`` sidecars and a
    transactional pipeline manifest, so running ``energon prepare`` would only
    rescan ~560 GB of immutable remote tars to recreate information the producer
    already published. Build the same factory directly from those trusted counts.
    """

    def __init__(  # pyright: ignore[reportMissingSuperCall]
        self,
        path: Any,
        shards: list[Any],
        *,
        worker_config: Any,
        max_samples_per_sequence: int | None,
    ) -> None:
        # Deliberately skips CrudeWebdataset.__init__, which reads .nv-meta and rescans
        # every shard; the attributes it would set are filled from the trusted manifest.
        self._decoder = None
        self._sample_loader = _identity_crude_sample
        self.path = path
        self.paths = [path]
        self.name = path.name
        self.shards = shards
        self.sample_excludes = set()
        self.split_part_files = [shard.name for shard in shards]
        self.training = True
        self.worker_config = worker_config
        self.shuffle_over_epochs = 1
        self.parallel_shard_iters = None
        self.max_samples_per_sequence = max_samples_per_sequence
        self.subset = None
        self.part_filter = _accept_all_parts
        self.subflavors = {}


def manifest_shard_layout(path: str) -> tuple[Any, list[Any]] | None:
    """Resolve encoder-recap's pipeline manifest into remote shard pointers."""
    root = EPath(path)
    state_path = root / "manifests" / "pipeline-state.json"
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_bytes())
    prefix = str(state.get("filter_version", "")).strip()
    total = int(state.get("published_sample_count", 0))
    num_shards = int(state.get("next_shard_index", 0))
    if not prefix or total <= 0 or num_shards <= 0:
        raise ValueError(f"invalid indexed-WDS pipeline state at {state_path}: {state}")

    first_manifest = root / "manifests" / "shards" / f"{prefix}-000000.tar.manifest.json"
    first = json.loads(first_manifest.read_bytes())
    shard_size = int(first.get("sample_count", 0))
    if shard_size <= 0:
        raise ValueError(f"invalid first-shard manifest at {first_manifest}")
    last_count = total - shard_size * (num_shards - 1)
    if not 0 < last_count <= shard_size:
        raise ValueError(
            f"pipeline state is inconsistent: total={total}, shards={num_shards}, "
            f"full_shard_size={shard_size}"
        )

    shard_root = root / "shards"
    shards = []
    for index in range(num_shards):
        name = f"{prefix}-{index:06d}.tar"
        count = last_count if index == num_shards - 1 else shard_size
        shards.append(ShardInfo(name=name, path=shard_root / name, count=count))

    # Every shard's random-access index must exist and match its sample count,
    # or a stale/incomplete publication silently mis-reads samples. The stats run
    # concurrently, so a remote store answers ~1.4k HEAD requests in seconds.
    def index_problem(shard: ShardInfo) -> str | None:
        index = shard.path.with_suffix(".tar.idx")
        expected = (shard.count + 1) * 8
        try:
            size = index.size()
        except (FileNotFoundError, OSError):
            return f"{index} is missing"
        return None if size == expected else f"{index} has {size} bytes, expected {expected}"

    with ThreadPoolExecutor(max_workers=min(32, len(shards))) as pool:
        problems = [problem for problem in pool.map(index_problem, shards) if problem]
    if problems:
        raise ValueError(
            f"{len(problems)} of {len(shards)} shard indexes are missing or stale: "
            + "; ".join(problems[:3])
        )
    return shard_root, shards


def resolve_wds_path(wds_path: str) -> str:
    """A full ``msc://…`` / ``s3://…`` URL or an ABSOLUTE local path (``/...``,
    e.g. a pre-staged copy on ``/gscratch`` or ``/scr``) is used verbatim; a bare
    container-relative path is resolved through the same MSC profile/container as
    ``dataset.folders`` (so ``yiming/bee_stage2/train-wds`` ->
    ``msc://azure/data/yiming/bee_stage2/train-wds``). Note energon's EPath wants a
    bare absolute path for the local filesystem, NOT a ``file://`` URL."""
    p = str(wds_path).strip()
    if "://" in p or p.startswith("/"):
        return p
    return remote_url(p)


def wds_dataset_provenance(wds_path: str) -> dict[str, Any]:
    """Return immutable publication evidence for manifest/resume equality."""
    resolved = resolve_wds_path(wds_path)
    root = EPath(resolved)
    state_bytes = (root / "manifests" / "pipeline-state.json").read_bytes()
    state = json.loads(state_bytes)
    prefix = str(state.get("filter_version", ""))
    shard_count = int(state.get("next_shard_index", 0))
    sample_count = int(state.get("published_sample_count", 0))
    first_manifest_path = root / "manifests" / "shards" / f"{prefix}-000000.tar.manifest.json"
    first_manifest = first_manifest_path.read_bytes()
    first_count = int(json.loads(first_manifest).get("sample_count", 0))
    last_manifest = (
        root / "manifests" / "shards" / f"{prefix}-{shard_count - 1:06d}.tar.manifest.json"
    ).read_bytes()
    last_count = int(json.loads(last_manifest).get("sample_count", 0))
    if (
        not prefix
        or shard_count <= 0
        or sample_count <= 0
        or first_count <= 0
        or last_count <= 0
        or first_count * (shard_count - 1) + last_count != sample_count
    ):
        raise ValueError("encoder-recap pipeline-state and shard manifests disagree")

    def digest(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    provenance = {
        "resolved_path": resolved,
        "filter_version": prefix,
        "published_sample_count": sample_count,
        "shard_count": shard_count,
        "pipeline_state_sha256": digest(state_bytes),
        "first_shard_manifest_sha256": digest(first_manifest),
        "last_shard_manifest_sha256": digest(last_manifest),
    }
    info_path = root / ".nv-meta" / ".info.json"
    split_path = root / ".nv-meta" / "split.yaml"
    if info_path.is_file() and split_path.is_file():
        info_bytes = info_path.read_bytes()
        split_bytes = split_path.read_bytes()
        counts = json.loads(info_bytes).get("shard_counts", {})
        if (
            len(counts) != shard_count
            or sum(int(value) for value in counts.values()) != sample_count
        ):
            raise ValueError("encoder-recap pipeline-state and .nv-meta/.info.json disagree")
        provenance.update(
            {
                "layout": "prepared_nv_meta",
                "nv_meta_info_sha256": digest(info_bytes),
                "split_sha256": digest(split_bytes),
            }
        )
    else:
        # The downloadable publication bundle carries producer manifests and
        # tar indexes instead of .nv-meta. ManifestCrudeWebdataset consumes this
        # layout directly, so provenance must not require Azure-only metadata.
        provenance["layout"] = "manifest_indexed"
    return provenance


def select_wds_task_encoder(dataset_config: Any, processor: Any, data_args: DataArguments) -> Any:
    """Pick the WDS task encoder mirroring the jsonl branch: generation ->
    bucketed -> plain."""
    task = str(getattr(dataset_config, "task", "understanding"))
    if task == "vision_distill":
        return WDSVisionDistillTaskEncoder()
    if task == "generation":
        gen_psz = getattr(dataset_config, "gen_patch_size", None)
        return WDSGenTaskEncoder(
            processor,
            data_args,
            resolution=int(getattr(dataset_config, "gen_resolution", 384)),
            caption_max_len=int(getattr(dataset_config, "gen_caption_max_len", 128)),
            patch_size=int(gen_psz) if gen_psz else None,
        )
    length_buckets = getattr(dataset_config, "length_buckets", None)
    if length_buckets:
        return WDSBucketedChatTaskEncoder(
            processor,
            data_args,
            list(length_buckets),
            batch_token_budget=getattr(dataset_config, "batch_token_budget", None),
        )
    return WDSChatTaskEncoder(processor, data_args)


def build_wds_train_loader(
    dataset_config: Any,
    processor: Any,
    data_args: DataArguments,
    batch_size: int | None,
    *,
    task_encoder: Any = None,
    worker_config: Any = None,
    **savable_loader_kwargs: Any,
) -> Any:
    """Stream a prepared energon CrudeWebdataset (``dataset.wds_path``) into the
    same trainer-ready batch dicts the jsonl loader yields.

    No jsonl download / index / metadataset generation — energon reads the
    ``.nv-meta`` dir directly. Multi-GPU rank sharding, savable resume, the
    watchdog and the model contract are identical to the jsonl path."""
    if _streaming_import_error is not None:
        raise ImportError(
            "dataset.wds_path requires the streaming dependencies — install "
            "megatron-energon (with the [azure-storage-blob] extra) and "
            f"multi-storage-client. Original error: {_streaming_import_error}"
        ) from _streaming_import_error

    path = resolve_wds_path(dataset_config.wds_path)
    if path.startswith("msc://"):
        _require_credentials()  # local-fs paths (tests) need no Azure creds
    # Every rank must agree on the same prepared dataset (else disjoint slices
    # would silently overlap / drop). The path fully identifies the source.
    _check_distributed_consistency(("wds", path))

    wc = worker_config or WorkerConfig.default_worker_config(num_workers=dataset_config.num_workers)
    if worker_config is None:
        # dataset.stream_seed_offset reseeds the shuffle and blend RNG; 0 keeps the
        # sample order every earlier run saw (trainer.seed does not reach energon).
        wc.seed_offset = int(getattr(dataset_config, "stream_seed_offset", 0) or 0)
    if task_encoder is None:
        task_encoder = select_wds_task_encoder(dataset_config, processor, data_args)
    # Token-budget bucketing sizes every batch itself; energon then requires the
    # loader-wide batch_size to be None ("one of the two should be None").
    if getattr(task_encoder, "batch_token_budget", None):
        batch_size = None

    manifest_layout = manifest_shard_layout(path)
    if manifest_layout is not None:
        shard_root, shards = manifest_layout
        factory = ManifestCrudeWebdataset(
            shard_root,
            shards,
            worker_config=wc,
            max_samples_per_sequence=dataset_config.max_samples_per_sequence,
        )
        log.info(
            "building manifest-indexed WDS loader on %s (%d shards, %d samples)",
            shard_root,
            len(shards),
            sum(shard.count for shard in shards),
        )
        dataset = task_encoder.build_train_datasets(
            datasets=[LoadedDataset(dataset=factory)],
            worker_config=wc,
            batch_size=batch_size,
            shuffle_buffer_size=dataset_config.shuffle_buffer_size,
        )
        savable_loader_kwargs.setdefault("checkpoint_every_sec", 900)
        return expose_bucket_batch_sizes(
            get_savable_loader(dataset, **savable_loader_kwargs), task_encoder
        )

    log.info("building prepared-WDS loader on %s", path)
    dataset = get_train_dataset(
        path,
        batch_size=batch_size,
        shuffle_buffer_size=dataset_config.shuffle_buffer_size,
        max_samples_per_sequence=dataset_config.max_samples_per_sequence,
        worker_config=wc,
        task_encoder=task_encoder,
    )
    # Mirror the jsonl loader: lengthen the rolling-checkpoint interval so the
    # (caught, non-fatal) SSL-socket PicklingError noise doesn't balloon the
    # logs over a multi-day stream (durable resume uses the separate coordinated
    # get_checkpoint). watchdog_initial_timeout_seconds is threaded in by the
    # caller (build_energon_train_loader).
    savable_loader_kwargs.setdefault("checkpoint_every_sec", 900)
    return expose_bucket_batch_sizes(
        get_savable_loader(dataset, **savable_loader_kwargs), task_encoder
    )
