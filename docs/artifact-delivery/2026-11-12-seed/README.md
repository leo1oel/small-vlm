# Seed Azure delivery closeout

Delivery is in progress. Closeout requires all requested artifacts verified on Azure and a GitHub PR submitted. Merge, W&B sync and separate scientific acceptance are not gates. Earlier dated snapshots are preserved in [the history](HISTORY-20261112.md).

| Scope                             | Verified delivery                                                                                          | Remaining                                                                                                       |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Historical models                 | 65 checkpoints / 620 model files accepted by original full readback and the recorded live metadata refresh | None for this model set                                                                                         |
| SMA-65                            | 10 checkpoints / 100 files and 15 public result archives                                                   | Recovery delivery                                                                                               |
| SMA-66                            | 10 checkpoints / 100 files and the paired readout                                                          | Five P-none checkpoints, twelve milestones, two single-pass diagnostics, inference cost and recovery delivery   |
| SMA-67 / #115                     | Approved scientific commit and tested operational adapters                                                 | CPU HDFS mirror, full smoke gate, two formal arms, prescribed final evaluations and all output delivery         |
| SMA-68 / #114                     | Approved scientific commit and tested operational adapters                                                 | Same original HDFS mirror, full smoke gate, one formal arm, prescribed final evaluation and all output delivery |
| Historical and new recovery state | Source census passed; worker-local disk has sufficient capacity                                            | CPU job `64bba955f90a2282` is preparing archives; 1,115 recovery archives are not yet delivered                 |
| Historical public records         | 5,259 members passed the retained local archive audit                                                      | Fourteen public objects are included in that CPU delivery job                                                   |

The [running continuation and bound source snapshots](closeout-continuation-a01/README.md) connect final training, evaluation, one CAPEval pass per arm, five-checkpoint model returns, lossless recovery/public artifact delivery, independent Azure manifest audits and PR publication. Seventeen CPU fixtures passed. Current formal submissions and downstream result jobs for SMA-67/68 are still zero; script readiness is not delivery completion.

The exact 575,135,408,302-byte original corpus is being transferred from Azure to digest-named HDFS storage on CPU, with full byte/SHA checks. GPU workers will directly read that corpus through HDFS FUSE and cache only the runtime, models and evaluation inputs on their actual local disk. No separate GPU benchmark is scheduled. The [active-input HDFS migration](hdfs-active-inputs-a01/README.md) adds one 16-reader CPU mirror. During this exact migration, combined reservations are capped at 32; normal admission returns to 16 afterward. Existing transfers and workers are preserved.

Recovery job `64bba955f90a2282` uses 8 CPU and 0 GPU. Its actual worker has about 3.14 TB free, above the approximately 786 GB initial requirement. Packaging, upload and full Azure readback remain distinct gates. The existing SMA-66 inference-cost job `b0f4e3ca964cb6fb` is on the older serial NAS checkpoint route: two of six checkpoints were ready at the bound observation, and GPU evaluation had not started. Its low-utilization warning is retained explicitly.

The [machine-readable index](index.json) remains incomplete until actual verified receipts exist for every group. Native submission, healthy transfer progress and a published PR do not by themselves establish delivery. Separate Tillicum analysis and scientific decision rules retain their existing ownership.

The model/runtime/checkpoint input route and unstarted SMA-66 evaluation adapters have now been prepared for HDFS. [Bound execution records](hdfs-active-inputs-a01/status.json) distinguish source reads from completed full-byte verification. No new SMA-67/68 GPU run has started yet.

Latest execution update (2026-11-13): [native HDFS preparation with 64 bounded input readers](hdfs-native-64-20261113/README.md) supersedes the earlier FUSE CPU transfer attempt. The killed cost task has a same-scope gated replacement; verified prior deliveries remain accepted. Complete Azure/PR closeout is still pending.

Latest update: [HDFS startup without repeated full readback](hdfs-fast-start-20261113/README.md), original SMA-67 four-GPU smoke submitted; uploads and Azure closeout remain in progress.

Latest: [Complete HDFS inputs and resumed original smoke/evaluation queue](hdfs-ready-resume-20261113/README.md). SMA-66 cost recovery is delivered; the complete project closeout remains pending.

## 2026-11-13 direct formal launch

The owner requested immediate formal training for SMA67/68 and removal of historical host/GPU UUID blacklists. All three prescribed formal arms are submitted; training data is read directly from HDFS. The complete smoke gate is not claimed as passed. Final evaluation, retained outputs and full Azure readback remain in the delivery queue. [Bound launch publications](direct-formal-20261113/).

## Recovery status, 2026-11-13

SMA67's two formal arms are running. SMA68 a11 stopped at a finite first-step loss difference; a12 preserves the original science and records the own-smoke comparison diagnostically. SMA66 has 15/16 closeout parts verified on Azure, and its final milestone evaluation has a native submission receipt after a read-only HDFS metadata timeout was reconciled. Overall delivery remains incomplete. [Bound recovery receipts](recovery-20261113-a12/).
