# Seed smoke processor-sidecar repair

The original runner adapter copied nine checkpoint files and omitted `preprocessor_config.json`. That omission bypasses the approved RawImageProcessor loading path. Both original attempts were stopped during input preparation, before any training step. Their native terminal receipts and public evidence are retained here.

The fresh a02 adapter copies all ten original checkpoint files and validates the sidecar bytes/SHA and equality with the embedded processor parameters before and after staging. Six CPU cases exercise the actual worker staging function, reproduce the old omission, accept both corrected packages, and reject missing or mismatched sidecars. The original full-data manifest, scientific commit, seed, batch shape and training code are unchanged. Unverified partial caches are preserved; only a complete identity-bound cache is reused.

`repair-status.json` records the exact deployed files and each stored representation. Files larger than 256 KB use deterministic gzip. This is a submitted smoke, not a submitted formal run or completed delivery.
