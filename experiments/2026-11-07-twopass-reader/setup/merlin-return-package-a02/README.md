# SMA-65 checkpoint return adapter

One CPU-only job per completed approved arm returns checkpoints 1000, 2500,
5000, 10000 and 22667, without optimizer or resume state. It calls the exact
approved `devtools/checkpoint_return.py` with an isolated record root, so the
frozen scientific checkout remains clean.

The worker stages all nine top-level files of each checkpoint to actual local
disk. It verifies the original source identity, full streamed SHA and local SHA,
then reuses only a manifest-bound cache with unchanged strict file identities.
Partials are retained and rejected. Local symlink views select only those nine
files without changing verified cache inode identities.

Azure credentials are resolved by the existing approved 1Password bridge at job
start into child environment only. No credential is written to a config or argv.
The approved uploader checks Azure byte counts and downloaded SHA; its existing
verified-blob reuse protocol is retained. The public return validation binds all
five returned checkpoints and every blob's byte count and SHA to local receipts.

Resource contract: 0 GPU, 4 CPU, 64000 MiB, 12-hour outer timeout. No job is
submitted by deployment. Each fresh config may be submitted exactly once;
unknown responses must be reconciled before any subsequent action.

Fresh unsubmitted a02 package: eight-reader runtime helper, original approved scientific code and protocol, actual formal controls a06 P / a07 P+R. Original deployed package remains unused and retained. New checkpoint returns are Azure without optimizer and outside the historical HF scope.
