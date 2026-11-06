# First-time CAPEval judges for the four completed SMA-60 reruns

Reuse the verified judge-input-a02 adapter and full official CAPEval manifest
(347 files / 125181180 bytes, commit 4097b9c8f246609b426f14791caf9f74e7e44657).
This prevents the previously diagnosed missing-module/ground-truth path problem.
No retry or repeated caption inference: these four arms have no judge submissions.
The unsubmitted generic f01 judge configs are explicitly held; submission rejects
any sign they were invoked. Three passes, eight API workers, all 300 images and
14965 checklist items per pass; original source and limits. Exact completed caption
gate/receipt/file hashes are bound at submission and checked again at worker start.
Runtime and complete judge inputs are staged CPU-only with original bounded full
SHA/identity/atomic cache rules; no GPU or corpus preparation. Secrets are resolved
in child memory after input/import checks; only public sanitized receipts are read.
