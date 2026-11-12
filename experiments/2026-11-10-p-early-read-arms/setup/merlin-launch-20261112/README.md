# Seed native launch, 2026-11-12

Scientific commit: `79a9203da45b1bfd79bf597c1824634413a5477f`. The `sources/` directory contains the exact deployed external adapter, config and native manifest. Files above 256 KB are stored with gzip. It does not change approved model or trainer code. `launch-status.json` binds each original file and its stored representation by byte count and SHA256; decompress `.gz` members to their original paths to reconstruct the package.

Each worker stages the frozen input manifest to local disk with full SHA and strict cache identity checks. The native adapter uses one eight-reader pool; the controller permits at most two pools and sixteen source streams across SMA-65/66/67/68 and recovery delivery. Smoke keeps its reservation through checkpoint staging for evaluation. Formal launch requires the complete smoke gate and matches its own step-one loss.

The owner requested launch and defined delivery closeout as all data on Azure plus a submitted GitHub PR. Submitted smoke is preparation; it is not a submitted formal run or completed delivery. Existing source data and outputs are retained.
