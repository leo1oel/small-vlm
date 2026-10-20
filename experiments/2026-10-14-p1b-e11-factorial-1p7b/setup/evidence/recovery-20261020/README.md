# PR73 targeted recovery, 2026-10-20

The three directories contain immutable adapter sources and public receipts, not reusable commands. Original GPU dispatch and recovery dispatch are consumed; do not invoke them again, including validation modes. `judge-20261020-a01` has one finite live dependency controller waiting for X-dist captions; do not duplicate it. Only jobs without terminal receipts may be queried natively.

`observation.json` is a timestamped snapshot, not live state. Its worker completion takes precedence over earlier native status. `transfer-and-validation.json` binds public files to their source and SHA256. Raw launch templates are intentionally omitted; their hashes remain in pins and submission receipts. No private logs or credential contents are included.

The fix stages only the original Stage-1 architecture manifest. The exact approved model code, weights, saved configs, checkpoints, seed, decoding and datasets are unchanged. The CPU/meta fixture proves the missing metadata dependency; original failures remain generic public RuntimeErrors. Current results are partial and must not trigger `results` status or a Gate B verdict.
