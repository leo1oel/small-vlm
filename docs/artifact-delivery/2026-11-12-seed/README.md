# Seed Azure delivery closeout

Delivery is complete under the owner-defined Azure-plus-PR criterion. The previous dated progress snapshots are preserved in [the history](HISTORY-20261112.md).

## Seed closeout completed

All requested Seed artifacts are verified on Azure and recorded in GitHub PRs. Source experiment PRs #102, #114 and #115 have merged; the final SMA-67/68 archive and audit records are published in delivery PR #116. This is the owner's completion criterion; merging, W&B synchronization and separate scientific acceptance are not delivery gates.

| Artifact group | Verified delivery |
| --- | --- |
| Historical models | 65 checkpoints / 620 files |
| SMA-65 | 10 checkpoints / 100 files, public results and recovery states |
| SMA-66 | 15 checkpoints / 150 files, all 16 remaining prescribed outputs and recovery states |
| SMA-67 / #115 | Two formal arms, 10 checkpoints / 100 files, final evaluations and all eligible output archives |
| SMA-68 / #114 | One formal arm, 5 checkpoints / 50 files, final evaluation and all eligible output archives |
| Historical/SMA-65/66 recovery | 1,129 data objects plus four metadata objects, full SHA and restoration verification |

[Machine-readable final index](index.json) and [bound final audit receipts](completed-closeout/). The new-arm manifests provide exact coverage of retained model/recovery state, smoke outputs, training metrics and public evaluation records, with explicit exclusions for credentials, private diagnostics, runtime caches, external links and preparation partials. Separate Tillicum analyses and scientific decision rules retain their original ownership.
