# Smoke observation failure: PR #89

See [summary.json](summary.json) for all 1 terminal smoke attempts. Each arm directory contains the exact public worker receipts and a `transfer.json` with full byte-count/SHA verification. Private logs were not read. No complete checkpoint-4 or full-precision step-1 record is available.

The [runtime diagnosis](numeric-log-format-diagnosis.json) identifies the rounded-string log format and the submitted adapter's incompatible numeric-only parser. This is not evidence of scientific instability. The [proposed remedy](../../public-metrics-proposal/README.md) is review-only. All formal runs and retries remain held.
