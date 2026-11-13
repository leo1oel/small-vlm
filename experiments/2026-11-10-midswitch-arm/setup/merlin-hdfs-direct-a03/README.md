# HDFS direct training-data route

The old worker adapter copies all 585,613,985,799 input bytes to each GPU worker before training. This operational a03 adapter retains the original approved science and full input identity, but caches only 10,478,577,497 non-training input bytes locally. It passes the complete 575,135,408,302-byte corpus to the unchanged Energon loader through an explicit Merlin HDFS FUSE mount.

```text
available preparation slot
  -> one CPU mirror: original Azure bytes -> digest-named HDFS corpus
  -> full source SHA256 and complete HDFS readback
  -> original approved smoke/formal gates
  -> GPU worker: local runtime/models + direct HDFS training data
```

The HDFS mirror uses eight total source streams, conditional Azure reads pinned to each blob ETag, temporary files, full SHA256, destination readback and atomic publication. The original 2,116-file manifest binds all shard, index and pipeline bytes. It preserves old partial mirrors. Its completion marker is written only after all files pass. The input source is the same original corpus, not a newly sampled or repacked dataset.

Existing a02 workers are unchanged. The new finite queue owns future submissions and retains the two-pool/sixteen-reader budget plus the 17 existing closeout entries. A live copy is not restarted for speed. A completed full a02 smoke may bind HDFS formals directly; a terminal zero-step input-preparation timeout or confirmed interruption permits one fresh a03 operational attempt. Other failures and unknown submissions require diagnosis. No standalone GPU mount or throughput benchmark is scheduled.

Validation: 12 CPU cases passed for copy integrity, global concurrency, corruption and interrupted-partial rejection, atomic publication, manifest-bound cache reuse, full smoke-to-formal binding and replacement eligibility. All approved arm/mode configuration compositions retain the original seed, precision, four-GPU batch shape, learning rates and horizon while resolving to the HDFS path. The original training and evaluation loop is unchanged. Azure metadata access was checked without reading payload; full corpus SHA verification remains a production mirror gate.

At this recorded snapshot, packages are deployed and the queue is waiting for an existing preparation slot. The complete HDFS mirror and HDFS-backed training have not started. This is not a throughput result, training completion or Azure artifact-delivery receipt. The [index](index.json) binds exact source/configuration and evidence bytes using deterministic gzip.
