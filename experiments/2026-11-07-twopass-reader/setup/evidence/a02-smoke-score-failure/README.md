# SMA-65 a02 smoke scoring failure

Both four-step training phases passed finite, world4, objective/config, precision,
anchor and memory checks. P step1 loss is 12.35725212097168 and its two-pass CE is
12.357720375061035; P+R matches both exactly. P loss differs from the registered
S-own anchor by 3.789e-5 relative (tolerance 1e-4). Peak memory is 39.4521 / 44.2563 GiB.
Both checkpoint-4 copies passed complete source/local SHA256 checks.

P then failed at 2026-11-07T19:00:57Z and P+R at 19:03:00Z: the unchanged
`eval_tier_a.slurm ... scores` child exited 1; wrapper exit 2. No COCO score file
was published. The public error provides the outer `child-exit` rule, not the
child exception, so the underlying cause remains unknown. This is not the earlier
invalid training-observer equality check, and is not evidence of a training, NAS,
CUDA or model root cause. Private logs were not read.

The original outputs, frozen packages and both checkpoint-4s are preserved. Both
jobs are terminal by worker completion and removed from native polling. Formal
runs remain 0/2 and no judge has started. The four independent prescribed
comparator evaluations continue under their original submitted configurations.

The spec says a smoke failure blocks formal runs until firstmate answers. A
concrete recovery scope for review is evaluation-only diagnosis from these exact
checkpoint-4s, at the same approved head, settings, items and tolerances, with
exception class/frame locations emitted publicly at production. Do not reread
private logs, rerun training or change scientific source. No recovery job has
been submitted and no smoke gate has been waived.

`file-identities.json` preserves the collected public source bytes and hashes.
`summary.json` distinguishes training completion from failed complete smoke gates.
