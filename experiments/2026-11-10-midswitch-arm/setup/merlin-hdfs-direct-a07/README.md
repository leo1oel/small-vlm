# HDFS direct-read execution

The original 2,116-file, 575,135,408,302-byte corpus is now being streamed from its pinned Azure objects into the existing HDFS mount on CPU devbox 63662. This is a detached CPU process, not a native GPU job. Four bounded source readers leave room for the existing preparations under the sixteen-reader global limit. No full corpus is stored on the devbox local disk or copied to GPU local disk. Model and evaluation inputs (10,478,577,497 bytes), plus the runtime, remain worker-local.

Independent HDFS CLI readback and FUSE access returned the same namespace receipt byte-for-byte. The detached worker's repeated CLI startup timed out; the successful separate preflight is now pinned in the launch package and reused only after checking its full SHA and strict current file identity. This is a verified preflight receipt, not a claim that the earlier timed-out processes passed.

A real HDFS fixture reproduced delayed mtime publication after a file was closed. The mirror now permits at most three metadata-settling attempts, performing a complete SHA read on every attempt and accepting only stable strict identity. A full partial is reused only after a fresh full SHA verification; truncated or corrupt partials remain rejected and preserved. Atomic publication and strict cache reuse passed both CPU tests and a real HDFS fixture. The four original complete partials were preserved and reverified.

The a07 GPU adapters are deployed. They wait for the complete manifest-bound CPU mirror, check the exact shared namespace receipt and immutable dataset on the GPU worker, and then run the original four-step numerical smoke and final-path evaluation/judge gates. Formal runs remain gated by those original results. Approved commits, arms, seed, GPU count and training horizons are unchanged. There is no separate GPU mount/throughput benchmark.

The finite continuation queue is running and preserves already submitted jobs. The bound snapshot below records actual verified bytes, file count and process identity. HDFS-backed GPU training has not started, the full corpus mirror is not yet complete, and Azure artifact closeout remains outstanding. The owner's closeout criterion remains all requested artifacts verified on Azure plus submitted GitHub PRs.

[Bound execution snapshot and source identities](index.json).
