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
