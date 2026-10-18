# Planned ReCap downloader restart at 64 workers

The wrapper now accepts 1–64 workers and defaults to 64. Only its concurrency
bound changes. The pinned original downloader at commit
`61b51460eb2b46eb62b53c34e41e7900539db9f7`, publication state SHA256, shard hashes,
fsynced file receipts, exclusive dataset lock and completion criteria are
unchanged. This is a coordinator-owned download, not a GPU benchmark.

Root performs this deliberate restart once:

1. Revalidate the current downloader PID and exact script/source/dataset command
    locally without exposing credentials or environment values. Preserve the
    current attempt's launch receipt, log and a copy of `download-progress.json`.
1. Send TERM only to that verified download process. Wait until it has exited
    and released its OS file lock before restarting. Do not remove the lock file
    or start a second acquisition while the first process still runs.
1. Preserve the dataset directory, all completed tar/idx/manifest files and
    `download-files.jsonl`. Do not delete or truncate the receipt. Existing
    `.part` files may remain; the unchanged canonical downloader restarts an
    incomplete file, rather than treating it as verified or resuming its bytes.
1. Copy this reviewed wrapper to a fresh coordinator attempt directory, such as
    `$VLM_SCRATCH/setup/download-recap-a02`, recording its SHA256 there. Keep the
    prior wrapper/log intact and do not update frozen GPU launch checkouts.
1. Use the existing download Python environment, pinned source checkout,
    unchanged dataset root and private child-only credential setup. Restart with
    `--workers 64`, writing a fresh attempt log and PID/exit receipt. Do not place
    credentials in the CLI, shell history, logs or copied files.

Invocation within that existing private child environment:

```bash
"$DOWNLOAD_PYTHON" "$NEW_ATTEMPT/fetch_recap_parallel.py" \
  --source-repo "$PINNED_SOURCE_REPO" \
  --dataset-root "$VLM_SCRATCH/datasets/encoder-recap-clean-v1" \
  --workers 64
```

Resume trusts only matching pinned, fsynced completed-file receipts plus current
file sizes; small metadata are rehashed. Completed receipt-verified tars avoid
another serial NAS hash scan. A trailing incomplete JSONL append is repaired by
the existing wrapper; an invalid interior record fails. Newly downloaded tars
still pass the original SHA256 check before publication. Only the complete
705-shard, 2,116-file verified receipt releases worker staging.

The 16-worker process used about 1.05 GiB RSS during transfer. Increasing worker
count also increases memory demand; record actual process memory alongside
normal download progress. No benchmark or separate test is required.
