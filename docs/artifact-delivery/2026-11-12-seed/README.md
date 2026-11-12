# Seed Azure delivery closeout

Delivery is in progress. Closeout requires all requested artifacts verified on Azure and a GitHub PR submitted. Merge, W&B sync and separate scientific acceptance are not gates. Earlier dated snapshots are preserved in [the history](HISTORY-20261112.md).

| Scope | Verified delivery | Remaining |
| --- | --- | --- |
| Historical models | 65 checkpoints / 620 model files accepted by original full readback and the recorded live metadata refresh | None for this model set |
| SMA-65 | 10 checkpoints / 100 files and 15 public result archives | Recovery delivery |
| SMA-66 | 10 checkpoints / 100 files and the paired readout | Five P-none checkpoints, twelve milestones, two single-pass diagnostics, inference cost and recovery delivery |
| SMA-67 / #115 | Approved scientific commit and tested operational adapters | CPU HDFS mirror, full smoke gate, two formal arms, prescribed final evaluations and all output delivery |
| SMA-68 / #114 | Approved scientific commit and tested operational adapters | Same original HDFS mirror, full smoke gate, one formal arm, prescribed final evaluation and all output delivery |
| Historical and new recovery state | Source census passed; worker-local disk has sufficient capacity | CPU job `64bba955f90a2282` is preparing archives; 1,115 recovery archives are not yet delivered |
| Historical public records | 5,259 members passed the retained local archive audit | Fourteen public objects are included in that CPU delivery job |

The [running continuation and bound source snapshots](closeout-continuation-a01/README.md) connect final training, evaluation, one CAPEval pass per arm, five-checkpoint model returns, lossless recovery/public artifact delivery, independent Azure manifest audits and PR publication. Seventeen CPU fixtures passed. Current formal submissions and downstream result jobs for SMA-67/68 are still zero; script readiness is not delivery completion.

The exact 575,135,408,302-byte original corpus is being transferred from Azure to digest-named HDFS storage on CPU, with full byte/SHA checks. GPU workers will directly read that corpus through HDFS FUSE and cache only the runtime, models and evaluation inputs on their actual local disk. No separate GPU benchmark is scheduled. The two-pool/sixteen-reader preparation budget remains enforced, and no active worker was hot-edited or restarted.

Recovery job `64bba955f90a2282` uses 8 CPU and 0 GPU. Its actual worker has about 3.14 TB free, above the approximately 786 GB initial requirement. Packaging, upload and full Azure readback remain distinct gates. The existing SMA-66 inference-cost job `b0f4e3ca964cb6fb` is on the older serial NAS checkpoint route: two of six checkpoints were ready at the bound observation, and GPU evaluation had not started. Its low-utilization warning is retained explicitly.

The [machine-readable index](index.json) remains incomplete until actual verified receipts exist for every group. Native submission, healthy transfer progress and a published PR do not by themselves establish delivery. Separate Tillicum analysis and scientific decision rules retain their existing ownership.
