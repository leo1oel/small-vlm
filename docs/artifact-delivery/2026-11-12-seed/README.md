# Seed Azure delivery closeout

All requested training, final evaluations, CAPEval judge passes and retained model-checkpoint deliveries are complete. Historical recovery and SMA-66 are closed under the Azure-plus-PR criterion. Only the complete SMA-67/68 output archives, independent delivery audits and final PR records remain.

| Scope | Verified state | Remaining work |
| --- | --- | --- |
| Historical / SMA-65 / SMA-66 | All prescribed models/results and the 622.27 GB, 1,133-object recovery bundle delivered and recorded | None |
| SMA-67 / #115 | Both 22,667-step runs, complete final evaluations, both 300-image judges and ten checkpoint returns complete; final scores/model paths published | 133.51 GB output/recovery archive and final Azure/PR checks |
| SMA-68 / #114 | 22,667-step run, complete final evaluation including geometry/centroid, one 300-image judge and five checkpoint returns complete; final scores/model paths published | 70.96 GB output/recovery archive and final Azure/PR checks |

SMA-68's bounded evaluation recovery passed. Ten previously complete score files were retained with exact byte/SHA binding; only the missing centroid and caption steps were resumed. Training, seed, model checkpoint, benchmarks and approved scientific head were unchanged.

Both archive jobs use CPU workers and bounded eight-reader source pools. Existing verified model blobs are reused by exact identity and full Azure readback; all other eligible retained outputs receive complete compression/restoration and Azure byte/SHA verification. Controller a09 publishes the final result records and then marks overall delivery complete.

A fresh HEAD check confirmed all 720 historical/SMA-65 model files still match their previous verified byte counts, SHA metadata and ETags. This is a presence refresh; original full-download verification dates remain explicit.

[Current machine-readable status](index.json), [complete posttrain and archive-submission receipts](archive-closeout-progress-20261113/), and [prior recovery snapshot](HISTORY-20261113-before-archive-closeout.md). Overall delivery is still incomplete until both archive audits and final result records pass. Merge, W&B sync and separate scientific acceptance are not delivery gates.
