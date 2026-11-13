# Seed Azure delivery closeout

All requested training and retained model-checkpoint deliveries are complete. Historical recovery and SMA-66 are closed under the Azure-plus-PR criterion. SMA-68 evaluation and the complete SMA-67/68 output archives remain in progress.

| Scope | Verified state | Remaining work |
| --- | --- | --- |
| Historical / SMA-65 / SMA-66 | All previously requested models/results and the 622.27 GB, 1,133-object recovery bundle delivered and recorded | None |
| SMA-67 / #115 | Both 22,667-step runs, full GPU evaluations, both 300-image CAPEval judges and ten checkpoint returns complete; scores/model paths published | Running 133.51 GB output/recovery archive, full Azure verification and final PR records |
| SMA-68 / #114 | 22,667-step training and five checkpoint returns complete; model paths published; ten completed score files verified and retained | Resumed centroid/captions, one judge pass, full output/recovery archive, verification and final PR records |

The first SMA-68 final-evaluation job stopped because its input preparation omitted the 5,000 ImageNet training images required by the single-pass centroid probe. The successor stages that exact existing HDFS subset, requires complete local SHA verification, and continues only centroid and captions. COCO-1000, ReCap-256, all likelihood outputs and geometry are bound by their original byte counts/SHA and preserved. Ten CPU recovery checks passed. No training, completed measurement, seed or scientific head was changed.

Controller a09 advances the remaining jobs through complete Azure verification and final PR publication, with no automatic native submission replay. The not-yet-started SMA-68 archive entrypoint reuses the HDFS runtime preparation already exercised by its completed CPU checkpoint-return job; the frozen SMA-67 archive job remains unchanged.

[Current machine-readable status](index.json), [recovery and continuation receipts](closeout-recovery-20261113/), [historical recovery audit](recovery-delivery-a01/audit.json.gz), and [previous snapshot](HISTORY-20261113-before-eval-recovery.md). Overall delivery remains incomplete until both new-arm archive audits and final result records pass. Merge, W&B sync and separate scientific acceptance are not delivery gates.
