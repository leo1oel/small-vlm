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

Attempt a01 started at 18:27:33 UTC and failed at 18:28:44 UTC before any payload
copy: native HDFS `mkdir -p` exceeded its 60-second bound. A separate read observed
NameNode failover/connect timeouts and the new root still absent; no owned HDFS
process remained. Attempt a02 preserves a01's receipts and uses a new temporary
directory, with one 180-second metadata-operation bound and explicit process-group
termination on timeout. This is one diagnosed retry, not an automatic loop. A
second identical failure stops this transfer step; downloading again cannot fix
an unavailable HDFS destination.

The operator additionally authorized direct source download if mirroring proves
slow and deletion of unused copies. Compare actual transfer progress with the
previous Azure download's approximately 83–140 MB/s before changing approach.
Do not run redundant full transfers simultaneously. Delete redundant training
payload only after the HDFS copy is verified and no active or future frozen
attempt depends on the NAS source. Keep required receipts and checkpoint/run
retention rules separate. No source payload has been deleted.

`mirror_recap_hdfs.py` runs on the transfer host without GPU allocation. It copies
only the canonical 2,116 payload files from the completed NAS download, using
native HDFS `put -t 16`. It rejects existing destinations, preserves partial
outputs on failure, and has no automatic retry. Every uploaded file is streamed
back through HDFS and checked against its original SHA256 and size. Only then
does it publish a completion marker and atomically rename the temporary directory.
Neither source data nor a training configuration is modified.

- NAS source: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/datasets/encoder-recap-clean-v1`.
- Final HDFS destination: `hdfs://harunava/home/byte_malia_gcp_aiic/liushuai/small-vlm/datasets/encoder-recap-clean-v1`.
- Temporary HDFS directory: final destination plus `.upload-a02` (a01 retained separately).
- Durable transfer receipts: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/hdfs-mirror-a02/` (a01 failure retained separately).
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

## Attempt a02 live observation

Started 2026-10-15 18:32:05.604238 UTC, PID 2256117, with the new `.upload-a02` destination. At 18:33:20 UTC it had advanced to `upload_shards`, after directory creation and manifest upload. This is a running transfer, not a verified mirror. A separate bounded `hdfs dfs -du -s` progress query timed out after 60 seconds; therefore no current throughput claim is made. The original canonical data and all frozen attempts remain intact.

## Attempt a02 stopped after repeated connection failures

At 18:48:08 UTC, a02 ended with failed status and wrapper exit 1. The upload log repeatedly reported `RpcChannel` connection timeouts and NameNode `FailoverFailedException` while querying destination metadata. The operator stopped only the verified owned HDFS upload process group (PID/PGID 2260808, parent 2256117); native child exit was -15, not a completed upload. Both processes were then confirmed gone. No source or partial destination was deleted. [Completion and stop evidence](evidence/hdfs-migration-20261015T1848Z/completion.json), [exact command/exit](evidence/hdfs-migration-20261015T1848Z/upload_shards.json), [connection log](evidence/hdfs-migration-20261015T1848Z/upload_shards.txt).

At that point the mirror was **not available**. This was the second transfer attempt affected by the same HDFS connection/failover problem; retries stopped until an actual connectivity change and reviewed recovery. The operator subsequently chose to wait for HDFS, then explicitly requested a recovery check and continuation after complete data verification on October 16. The canonical NAS data is retained; no NAS-to-local training fallback is authorized.

## October 16 recovery and retained-partial transfer

At 03:39:38 UTC the native client successfully listed the dataset parent, created
an isolated probe directory, uploaded 52 public bytes, and read those exact bytes
back with matching SHA256. This is a bounded read/write recovery check, not a
claim that the complete corpus is available. The [actual recovery receipt](evidence/hdfs-recovery-20261016T033938Z/hdfs-recovery-check-20261016T033938Z/completion.json)
has SHA256 `69f8b87a2a9665dfdb89229b6c49f862ac2a9f6084829255610b81f36302f4c7`.

The retained `.upload-a02` contains 985 canonical, size-matching candidate files
(109,554,004,302 bytes). The other 1,131 files (465,581,404,000 bytes) need uploading
from the original NAS corpus. Size matches are only reuse candidates: **all 2,116
files still require complete HDFS readback and SHA256/size verification**. Partial
`_COPYING_` files are excluded, and the old directory is preserved.

Attempt a03 started at 03:48:07 UTC and stopped at 03:48:22 before copying any
payload. Its absence guard rejected the native client's normal nonexistent-path
response: exit 1, empty stdout and exactly `exit status 1\n` on stderr. The
[failure receipt](evidence/hdfs-recovery-20261016T033938Z/hdfs-mirror-a03/completion.json)
and [bounded diagnosis](evidence/hdfs-recovery-20261016T033938Z/hdfs-mirror-a03/existence-diagnosis.json)
are retained. This is an adapter check failure, not evidence of a new NameNode
outage. The a03 process exited; it was not restarted or edited.

`mirror_recap_hdfs_a04.py` changes only the attempt identity and the absence
guard: it accepts that exact native response while still rejecting existing
destinations, RPC/failover diagnostics, and unexpected output. Five focused CPU
cases passed in [guard validation](evidence/hdfs-recovery-20261016T033938Z/a04-absence-guard-validation.json).
Script SHA256: `5c59be14a527766b5086ea1d29039c29db206ff01509b5a801522106381af4d0`.

The [a04 launch receipt](evidence/hdfs-recovery-20261016T033938Z/hdfs-mirror-a04-launch.json)
records the single launch at 03:50:10 UTC, PID 2708916, with zero GPUs.
Durable state is `$VLM_SCRATCH/setup/hdfs-mirror-a04/`; the new destination is
`.upload-a04`. It copies the old candidates without deleting them, uploads only
the missing canonical files with native `put -t 16`, verifies every destination
file, checks the exact inventory, publishes the marker and original receipt,
atomically renames the directory, and reads the final marker/receipt back.
There are no automatic retries and no concurrent download pipeline.

At the initial observation this attempt was **running, not verified**. No new training job had been submitted.
PR41/43 and subsequent PR50/51 continue to require actual mirror completion,
new HDFS transport/source audit/immutable launch checkouts, and their original
scientific gates. Completed GPU checks remain valid; no optional benchmark or
duplicate precheck is added. All old attempts, data, runs and checkpoints remain.

## Attempt a04 stopped: full upload still encounters NameNode failures

The small read/write recovery check did not establish sustained availability for
the complete upload. The a04 upload log again reported `FailoverFailedException`,
`ConnectTimeoutException` and `No route to host` for NameNode endpoint
`fdbd:dc61:a:14::107:65212`. Thirty matching error lines were present before stop.
At 04:21 UTC a bounded listing succeeded and found 1,024 canonical files with
matching sizes, totaling 131,522,662,318 bytes, plus 536,870,912 partial-copy bytes.
Those are an intermediate inventory observation, **not SHA256-verified files or
a final mirror**.

At 04:23:48 UTC only the verified owned upload process group 2875461 (parent
2708916\) received SIGTERM. The native wrapper had exec'd `hdfs_cli hdfs`; the
first stop guard sent no signal because argv differed, then the exact actual
argv, all source arguments, destination, parent and process group were checked.
The [stop receipt](evidence/hdfs-a04-stopped-20261016/operator-stop.json) preserves
the complete command and error observations. Native upload exit was **-15**;
the mirror wrapper recorded **failed / exit 1**, elapsed 2,018.08 seconds. This
was an operator stop after repeated errors, not a successful upload or a natural
native failure. [Completion](evidence/hdfs-a04-stopped-20261016/completion.json),
[native command/exit](evidence/hdfs-a04-stopped-20261016/upload_shards.json),
[original upload log](evidence/hdfs-a04-stopped-20261016/upload_shards.txt.gz), and
[process exit verification](evidence/hdfs-a04-stopped-20261016/processes.json)
are retained with transfer hashes. The original log is stored as deterministic gzip;
decompression reproduces its original bytes and SHA256, including trailing spaces.

No verified HDFS mirror or new training submission exists. Do not start a05 or
another full download without new evidence that the NameNode connectivity issue
is resolved and a reviewed recovery. All old partial directories and the canonical
NAS corpus remain intact. PR41/43 HDFS stager drafts bound to a04 were never
committed, frozen, gated, or executed; those draft files were removed after a04
failed. PR41/43 launch checkouts and original passed dependencies are unchanged.
