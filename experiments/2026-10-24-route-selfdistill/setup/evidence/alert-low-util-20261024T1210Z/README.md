# Smoke preparation: low-utilization alert

Observed 2026-10-24, 20:09–20:12 SGT. The original smoke allocation is still copying inputs; neither smoke training nor formal training has started.

- [Forwarded alerts](alert-source.json): four GPUs averaged 0% SM and GPU utilization over the reported two-hour window. A 21:02–21:03 SGT kill window is inferred from the messages, not a confirmed platform deadline.
- [Public copy tail](cache-recap-inputs.tail.log) and [derived diagnosis](diagnosis.json): 329,597,267,968 of 575,135,408,302 bytes copied at 20:11:26 SGT. The last ten-minute rate was 42.1 MiB/s. Holding that rate projects copy completion at about 21:44 SGT, before the additional full SHA verification.
- The unchanged [worker adapter](../../merlin-a01/worker.py) gives each input cache 10,800 seconds. The [phase start](phases.jsonl) places this cache deadline at approximately 20:44:58 SGT. Finishing the remaining copy before it would require about 116.4 MiB/s, plus time for verification.
- [Worker identity](start.json), [preflight](worker-preflight.json), [verified model/evaluation cache](models-eval-inputs-cache.json), and [native observation](native-observation.json) identify the original running job. No completion receipt existed at capture time.
- [Disk probe](disk-observation.json): current free space remains unverified. Direct read-only SSH stopped at host-key verification; it was not bypassed. The model cache receipt establishes an overlay filesystem, and the unchanged cache code checked sufficient free space before copying. Neither fact establishes current remaining capacity.
- [Transfer and source identity](transfer-and-identity.json) records the exact public-file bytes/SHA and confirms the approved launch checkout is clean and the deployed adapter sources match their pinned hashes. No private log or credential was read.

The evidence establishes an inadequate preparation deadline at the observed throughput. It does not establish the cause of the low copy throughput. The current job and partials remain untouched. No new submission, restart, cancellation, resource increase, scientific change or utilization-rule bypass was performed. Any later recovery must first establish the original attempt's terminal state and preserve input identities and validated partials; consumed controllers cannot be replayed.
