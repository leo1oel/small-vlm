# CPU-only exclusion preparation recovery a02

The original CPU preparation ended at 2026-10-24 20:35:02 SGT with `TimeoutError` in `cache-recap-inputs`, after its fixed three-hour cache budget. The last public transfer counter was 408,949,553,152 of 575,135,408,302 bytes; this is not SHA validation or completed preparation. No exclusion hashes or training were produced.

This fresh one-shot CPU job keeps the approved scientific checkout, manifests, eight-reader bound, full SHA validation, atomic publication, strict cache identity checks and original exclusion builder unchanged. Its ReCap cache budget is eight hours and the outer job budget twelve hours. The original two-hour exclusion build budget is retained. It adds periodic free disk bytes to the public copy receipt. This is a targeted preparation-timeout recovery, with no GPU allocation or changed experiment arm.

Submission and worker startup both verify the original failed completion's exact SHA, phase, approved head and error type. The submit adapter accepts only PR80 CPU exclusion preparation. Existing a01 controllers remain consumed. An uncertain submission must be reconciled, never repeated.

Original output and partial directories remain untouched. Partial files are not trusted from size or copy counters. If the selected worker exposes an incomplete cache, the original fail-closed check stops for review; this recovery does not delete it or claim that copied bytes resume across workers. Complete caches are reused only through the original manifest and strict file-identity receipts.

`local-validation.json` records 14 passing CPU tests; `validate_cpu_recovery.py` reproduces the original copy-integrity tests plus CPU/predecessor gates, one-shot submission behavior and free-disk reporting. No real scheduler is invoked by the tests.

ImageNet gated access remains unresolved; this job only rebuilds the prescribed exclusion artifact. Stream benchmark, GPU smoke and formal training remain unsubmitted.
