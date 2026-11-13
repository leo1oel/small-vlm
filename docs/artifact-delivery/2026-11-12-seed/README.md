# Seed Azure delivery closeout

Delivery remains in progress under the owner-defined Azure-plus-PR criterion. Merge and separate scientific acceptance are not delivery requirements.

## Current verified state

| Scope | State | Remaining work |
| --- | --- | --- |
| Historical models | 65 checkpoints / 620 files verified present in the recorded audit | No model re-upload required |
| SMA65 | Models and public results delivered | Recovery bundle below |
| SMA66 / #102 | 15 checkpoints / 150 model files and all 16 prescribed remaining outputs verified on Azure and published | Recovery bundle below |
| SMA67 / #115 | Two formal arms training on HDFS | Final training, evaluations and complete artifact delivery |
| SMA68 / #114 | Recovery a12 is genuinely training past step 1 | Final training, evaluation and complete artifact delivery |
| Historical / SMA65 / SMA66 recovery | All 1,129 payloads staged and SHA verified; Azure upload with full-object readback in progress | Finish remaining blobs, verify manifest and publish audit |

## Remaining queue

1. Complete and verify all historical/SMA65/SMA66 recovery objects on Azure, then publish the bound audit.
2. Finish SMA67 and SMA68 training, one prescribed final evaluation and one CAPEval judge pass per arm.
3. Return all five retained model checkpoints per arm, archive every eligible formal/smoke/recovery output, and verify complete Azure coverage.
4. Publish results to #114/#115 and mark #116 complete only after all delivery audits pass.

The active controller advances completed arms independently. Twenty-four CPU checks passed; the remaining-list publication bug and the nonexistent-smoke archive-root bug are fixed in the future closeout entrypoints. Running training/upload jobs are unchanged.

[Exact progress and bound receipts](index.json). [Current evidence](closeout-progress-20261113/). [Earlier progress snapshots](HISTORY-20261113-progress.md).

Recovery delivery verified: 1,129 data objects plus four metadata objects. All uploaded objects have full Azure byte/SHA readback receipts; the audit independently downloaded the exact Azure manifest and matched every object identity. The recovery bundle covers historical experiments and SMA-65/66. New SMA-67/68 results and recovery states are separate remaining work. [Audit and bound receipts](recovery-delivery-a01/audit.json.gz).
