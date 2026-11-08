# SMA-62 final CAPEval CPU package, a03

Three prescribed judge passes on each final arm, 300 images per pass, with the approved CAPEval entrypoint and worker-local runtime/judge-input caches. Four zero-GPU jobs are prepared only after their own completed final evaluation and full SHA validation. This package does not train, generate captions, submit on its own, or retry jobs. Existing judgment outputs reject a fresh submission.
