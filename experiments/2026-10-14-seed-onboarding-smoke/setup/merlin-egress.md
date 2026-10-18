# Prepared compute-node egress and Azure range probe

`merlin-egress.yaml` requests one H100 / 8 CPU / 64 GiB on the same AZURE2 guarantee
queue as the GPU compatibility check. It uses system Python, curl and the prepared
NAS `op` executable; it does not stage the 8-GB GPU runtime or execute GPU kernels.
The immutable checkout is `small-vlm-launch-egress-a01` under the user NAS root.

The wrapper uses the repository's secret loader with the configured token **file**.
No token or derived key is in the manifest, command arguments, receipts or logs.
The original `bash devtools/check_egress.slurm` runs unchanged with a 300-second
limit; only its three contract summary lines and return code are retained, because
unfiltered external-command errors are not safe to log with authenticated requests.

The added probe reads four disjoint 64-MiB ranges (256 MiB total) from the canonical
ARM-E `model.safetensors` blob specified by `devtools/fetch_azure_assets.py`.
Four threads each make one authenticated HTTPS request, validate HTTP 206 and the
exact Content-Range, count the bytes actually received and discard them. Redirects
are refused, bodies are never saved, and URL/headers/exception text are never
printed. The probe has a 220-second shared deadline plus at most 20 seconds for an
in-flight socket read. There are no retries or background download processes.

`bandwidth.json` records per-range requested/received bytes and time, aggregate
elapsed time and `received_bytes * 8 / elapsed_seconds / 1e9` in Gbit/s, including
TLS/request setup. Partial/failed ranges remain explicit. Compare a fully completed
probe with the runbook's **0.5 Gbit/s per 4-GPU node** planning threshold; this is
one worker's short network sample, not proof of sustained four-GPU loading,
Energon/MSC correctness, image decoding, a verified checkpoint, or training success.

Before submitting, freeze the staged YAML and create the actual submission receipt
at `$VLM_SCRATCH/setup/egress-a01/submission.json` as soon as Merlin returns the id:

```json
{"job_id": "ACTUAL_16_HEX_MERLIN_ID", "attempt": "egress-a01", "manifest_sha256": "SHA256_OF_EXACT_SUBMITTED_YAML"}
```

The wrapper waits up to 30 seconds, validates that record, and never invents a
Slurm id. A fresh worker directory receives `reachability.json`, `bandwidth.json`,
sanitized `checks.log` and create-only `completion.json`. The final receipt is also
printed to task stdout. There is a 600-second inner bound and a 660-second outer
bound plus termination grace; failure or missing completion never means pass.
Use a new attempt and immutable checkout after any submission. No submit command
is executed by these files.
