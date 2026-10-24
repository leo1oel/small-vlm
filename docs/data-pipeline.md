# Data pipeline

This note holds the data-loading details that used to live in `AGENTS.md`, which now links here.
It covers the energon streaming loader that every current caption run uses, its known failure modes, and the local-JSON path.
For the media-sentinel contract that both paths must keep, see [model-invariants.md](model-invariants.md#media-sentinels-must-match-queued-features).

## Energon train-loader layouts

`build_energon_train_loader` supports two layouts, and a `DatasetConfig` sets exactly one of `dataset.folders` or `dataset.wds_path`.

- **Loose JSONL** (`dataset.folders`): one `train.jsonl` per blob folder plus loose media files, and `cook_mm_chat` fetches each image with one Azure GET through `media_root.get(path)`.
    The first use downloads each JSONL and builds its index locally; media always streams lazily.
    `config/dataset/energon-vision.yaml` is the current example.
- **Prepared CrudeWebdataset** (`dataset.wds_path`, `data/energon_wds.py`): the output of `energon prepare`, with `{00000..NNNNN}.tar` shards that carry the image bytes and a `.nv-meta/` directory.
    `cook_mm_chat_wds` reads image bytes from the in-tar sample fields (matching by JSON-path basename, else a positional fallback over sorted image fields) and fails loudly on an in-tar audio item, since prepared-WDS audio is unsupported.
    One sequential GET streams about 10k samples, so there are far fewer slow per-image round trips.
    `config/dataset/energon-bee-stage2-wds.yaml` (`msc://azure/data/yiming/bee_stage2/train-wds`) is the example.

The WDS task encoders subclass the JSONL ones and override only `cookers`, so encoding, collation, bucketing, query injection and savable resume are shared.

## Sharp edges

1. **The "PicklingError" is an energon watchdog stack dump, not a pickling bug.**
    It fires when the cold Azure shuffle-buffer fill exceeds energon's 60 s watchdog; fork never pickles.
    The loader sets `watchdog_initial_timeout_seconds=600` to cover the cold fill (about 111 s measured for bee_stage2) and keeps the 60 s steady-state watchdog.
    Do not add a `num_workers=0` guard: it roughly halves throughput.
    Use `dataset.num_workers` 8 to 12.
1. **Energon owns the workers.**
    `dataset.num_workers` controls loading and rank sharding for `type: energon`; `trainer.dataloader_num_workers` is ignored there (`train.py` logs this), and the map-style sampler flags are rejected.
1. **`dataset.conversation_kind` gates template validation.**
    `validate_dataset_config` rejects the two-turn `plain` caption template on a dataset marked `instruct`, because `plain` drops all human text except media placeholders; mark two-turn caption data `caption`, and `auto` (the default) skips the check.
1. **The collator truncation guard must not raise.**
    When right-truncation at `model_max_length` would drop a media sentinel, the collator drops the orphaned trailing feature and warns, keeping sentinel and feature counts aligned; a raise inside energon's savable pipeline can crash-loop deterministically on resume.
1. **GPU launches need `nvcc` on `PATH` even with `trainer.deepspeed=null`.**
    accelerate's `extract_model_from_parallel` imports DeepSpeed, whose op-builder probes `nvcc` at import, so trainer construction fails with `FileNotFoundError: .../bin/nvcc` without a CUDA toolkit module loaded (see [installation.md](installation.md)).
1. **The multi-storage-client cold-cache lock lands at a root path.**
    `CacheManager.acquire_lock` in multi-storage-client (locked at 0.49.0) joins the cache directory with an absolute remote key, which drops the cache prefix, so the first cold read of a `wds_path` stream fails with `PermissionError`.
    `_bootstrap_env` applies `_patch_msc_cold_lock_path`, which strips the leading slash so the lock sits under the cache directory.
    Keep the patch until upstream fixes it.
    The MSC cache defaults to `~/.cache/vlm/msc-cache`; set `MSC_CACHE_DIR` to scratch on clusters with a small home quota.
1. **`resolve_wds_path` passes an absolute local path through unchanged.**
    A pre-staged shard directory such as `/path/to/staged-shards` is used as-is, a full `msc://` or `s3://` URL is used as-is, and only a bare container-relative path is resolved to `msc://`.
    energon's `EPath` wants the bare absolute path, not a `file://` URL.
    Pinned by `tests/test_energon_wds.py::test_resolve_wds_path`.

## Corrupt and empty samples

`encode_sample` is wrapped with `@skip_corrupt_samples` (`energon_dataset.py`).
A truncated image makes PIL raise `SyntaxError`, which energon treats as a system exception and turns into `FatalSampleError`, killing the worker, the rank and the whole torchrun job; one bad image in Honey-Data-1M once killed a run thousands of steps in.
The wrapper turns any per-sample encode exception into energon's `SkipSample`, logs one warning with the key and shard plus a running drop count, and continues.
A configured energon error handler cannot rescue this case, because system exceptions bypass it.
The WDS encoders inherit the wrapped `encode_sample`; a subclass that overrides it must re-apply the decorator.

Because `SkipSample` bypasses energon's own failure tolerance, the wrapper keeps a per-worker consecutive-skip counter that resets on any successful encode.
At `VLM_MAX_CONSECUTIVE_SKIPS` (default 100, `0` disables) it raises `FatalSampleError`.
This catches only systematic failure, such as a code bug or a misconfiguration that makes every sample fail and would otherwise hang the run at zero throughput.
It deliberately does not stop for isolated bad samples or one corrupt shard interleaved with good data.

About 8.7% of the `data/audio` corpus's `train.jsonl` lines are aborted-export stubs with `messages == []`, clustered by source.
`encode_sample` raises `SkipSample` for them directly, and deliberate skips are re-raised without counting toward the consecutive-skip limit, so a long run of stubs cannot trip `FatalSampleError`.
LibriSpeech in that corpus is templated as "Describe" rather than "Transcribe", so re-template it before using it for ASR.
Pinned by `tests/test_energon_skip_corrupt.py`, including `test_empty_messages_stub_skipped_uncounted` and `test_deliberate_skipsample_passes_through_uncounted`.

## Local dataset files

The local-JSON path (`data/dataset.py`) loads a direct dataset file through `_load_local_records`.
A `.json` file is one JSON array of samples, a `.jsonl` file is one object per line with blank lines skipped, and any other extension is rejected.
A bare `dataset.path=foo.jsonl` works as well as JSONL inside a YAML mixture.

## Streamed Stage-1 images (`hf_stream_mix`)

`dataset.type: hf_stream_mix` (`data/hf_stream_distill.py`) feeds Stage-1 distillation from several Hugging Face image datasets without downloading them, plus optionally the local ImageNet train split; `exp-campaign-s1-arm-e-mix.yaml` is the example and the only user.
Each entry of `dataset.stream_sources` names a repository, the commit it is pinned to, globs of its parquet or WebDataset tar files, the image column or tar extension, a weight and its loader workers.

- **Mixing** is deterministic: every microbatch takes a fixed number of decoded image rows from each source, set by a carry-over apportionment of the weights that keeps each source's running count within one row of its share, so the per-source image totals of a run are in its `vision_distill_config.json` before it starts (`dataset_mixture`).
    Each source has its own `DataLoader`; ranks take every `world_size`-th file and `datasets` splits a rank's files among that source's workers, so a source needs at least `world_size x workers` files.
- **Connections**: a streaming worker reads one file at a time over one HTTP connection, and `dataset.max_stream_connections_per_rank` (default 8) bounds the sum of a rank's streaming workers.
    A source's `local_dir` holds any files a cluster has already downloaded, laid out as in the repository (`hf download --repo-type dataset --revision <sha> --include ...`); those are read from disk after a size check against the Hub, the rest stream, and nothing is cached otherwise.
- **Resume**: each batch carries its worker's `datasets` state, and `HFStreamStateCallback` writes the mixing loader's state (per source and worker, plus the scheduler's row counts) to `checkpoint-<n>/hf_stream_state_rank<r>.json`.
    A resumed run continues every stream where the checkpoint left it and refuses another world size, batch size or worker split, so no image is shown twice; it skips what sat in the shuffle buffers, the untaken rows of a source batch the scheduler had begun, and the remaining pages of a document.
    The local ImageNet source resumes exactly (sampler epoch and batch).
- **Exclusion**: `dataset.exclusion_hashes` holds a pair of 64-bit difference hashes (`data/image_hash.py`: luminance gradients across a 9x8 and an 8x9 grid) for every encoder-recap-clean-v1 image and every evaluation image (COCO-1000, ReCap-256, CAPEval, POPE, SugarCrepe), built once by `devtools/build_stage1_exclusion_hashes.py`, and `exclusion_hashes_sha256` pins the file.
    A streamed image is dropped before preprocessing when one listed pair is within `dataset.exclusion_hamming_radius` bits (default 2) of it in both hashes; the drops are counted per source in the stream state, and the local ImageNet source is not filtered.
    The radius catches re-encoded copies, since JPEG noise flips a bit wherever neighbouring cells of a flat region are nearly equal; requiring both directions spares images that only share a layout (product shots on white, web pages, document pages), which a single hash within 2 bits excluded at 5-26% per source on Tillicum; heavily cropped copies still pass.
- **Multi-page images**: `max_frames` reads up to that many images per row: the frames of a multi-frame image (a document TIFF) or the items of a list-of-images column (the pages of a Docmatix document).

`devtools/benchmark_stage1_stream.slurm` measures one rank of the stream on a CPU-only job: every source alone, then the mixture with a resume.

