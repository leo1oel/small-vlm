# HDFS launch without repeated full readback

At the user's explicit request, repeated full HDFS SHA readback no longer blocks GPU submission. The original SMA-67 four-H100 smoke is submitted as `de1ab5996432553c`, Trial `304496182`. The captured scheduler observation reports queued; no training step has been observed. SMA-68 remains in the finite continuation queue.

```text
original input manifest
  -> copy only missing inputs (corpus: 16 readers; assets: 64 readers)
  -> metadata readiness, explicitly full-SHA=false
original four-GPU smoke submission
  -> HDFS-sourced worker-local runtime/models
  -> original complete corpus available
  -> direct HDFS FUSE training reads
```

The metadata census found 1,266 existing corpus files (228,870,432,894 bytes) and 850 missing files (346,264,975,408 bytes). The missing 424 index files were prioritized and copied; tar payloads are still being uploaded. Missing bytes are a separate condition from skipped validation. Original scientific commits, arms, seeds, training data identities, anchors and GPU counts are unchanged.

Previously verified files and interrupted partials are preserved. New missing source files retain their original source SHA and size checks; HDFS startup readiness uses metadata and does not claim full payload readback. Runtime/model copies still verify their worker-local contents. Twelve CPU transport tests and two startup-gate tests passed; the latter reject absent payloads and record the waived integrity level honestly. Both 13,649-file local-input mappings still match the original manifests. A duplicated CPU reservation was corrected; the original smoke fits the existing 96-reader migration cap.

The finite launch and publication continuations are running again. Training and Azure delivery remain pending. Final closeout still requires verified Azure delivery and paths/evidence in GitHub PRs; this startup-validation waiver does not declare Azure artifacts delivered. Earlier native-mirror-running records are historical and superseded by this update.
