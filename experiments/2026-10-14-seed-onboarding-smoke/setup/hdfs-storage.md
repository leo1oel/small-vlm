# HDFS distribution requested by the operator

On 2026-10-16 (Singapore time), after the completed Smoke 1 results, the operator
requested HDFS for subsequent data distribution. This supersedes the previous
NAS-only preference. Training continues to read the same complete corpus from
worker-local disk, with the same manifests, indexes, hashes and sample ordering.
Existing submitted jobs and immutable launch checkouts keep their actual storage
route; do not restart them or edit their source to apply this change.

The transfer host's native `hdfs dfs -help get` confirms parallel files (`-t`)
and parallel chunks (`-c`, `--ct`); no separate `hdfscopy` command is on PATH.
This establishes capability, not a measured speed for this dataset. The existing
NAS stages took 3,769.3 and 4,305.1 seconds for 575,135,408,302 bytes. Measure any
HDFS improvement from actual staging, without an additional GPU benchmark.

## Mirror attempt a01

`mirror_recap_hdfs.py` runs on the transfer host without GPU allocation. It copies
only the canonical 2,116 payload files from the completed NAS download, using
native HDFS `put -t 16`. It rejects existing destinations, preserves partial
outputs on failure, and has no automatic retry. Every uploaded file is streamed
back through HDFS and checked against its original SHA256 and size. Only then
does it publish a completion marker and atomically rename the temporary directory.
Neither source data nor a training configuration is modified.

- NAS source: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/datasets/encoder-recap-clean-v1`.
- Final HDFS destination: `hdfs://harunava/home/byte_malia_gcp_aiic/liushuai/small-vlm/datasets/encoder-recap-clean-v1`.
- Temporary HDFS directory: final destination plus `.upload-a01`.
- Durable transfer receipts: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/hdfs-mirror-a01/`.
- Canonical download receipt SHA256: `309c5c3ec3313b03d1f2213f8b0d59d6d575cd63ef27d0bbdb4c1ae2224ca694`.

An upload start is not a ready mirror. Future launch preparation must require
actual `completion.json` with verified status, the canonical receipt identity,
and the published HDFS marker. The worker's parallel HDFS copy must still verify
all local sizes/SHA256 and free space before invoking the unchanged trainer.
Existing local copies may be reused only under the original host/file integrity
contract. A missing or incomplete mirror must not silently release a training job.

This change does not resolve PR50's stopped retries, Smoke2 numerical validation,
or the outstanding hardware and experiment-spec requirements. It does not change
Smoke1's completed results or grant permission to occupy GPUs while waiting.
