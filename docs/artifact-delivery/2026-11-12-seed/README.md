# Seed Azure delivery closeout

Delivery is in progress. The owner defines closeout as all requested experiment artifacts verified on Azure and a GitHub PR submitted. PR merge, W&B synchronization and further scientific acceptance are separate states and do not gate this delivery criterion.

The machine-readable [index](index.json) links the captured byte counts and SHA256 receipts. Bound JSON receipts use deterministic gzip to preserve their exact bytes through repository formatting; the index records both original and stored identities.

| Scope                             | Verified delivery                                                                                                | Remaining                                                                                                    |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| SMA-59 through SMA-62 models      | All 65 checkpoints, 620 model files, 231,014,301,023 bytes match live Azure sizes and `verified_sha256` metadata | None for these accepted model files                                                                          |
| SMA-65                            | 10 checkpoints, 100 model files, 32,349,477,532 bytes; 14 public result archives                                 | Recovery states and the final consolidated delivery index                                                    |
| SMA-66                            | P+SEP's 5 checkpoints and 50 files; final results and the 13-contrast/3-interaction paired readout               | Remaining 10 model checkpoints, 12 milestones, 2 single-pass diagnostics, inference cost and recovery states |
| SMA-67 / PR #115                  | Approved native launch and submitted P/A/M smoke                                                                 | Two formal runs, evaluation and artifact returns after the full smoke gate                                   |
| SMA-68 / PR #114                  | Approved native launch and submitted mid-switch smoke                                                            | One formal run, evaluation and artifact returns after the full smoke gate                                    |
| Historical and new recovery state | Existing 715 gzip archives have full restoration verification; 400 new state files are inventoried               | CPU delivery package a02 is deployed and queued, not delivered                                               |
| Historical public records         | 5,259 members passed local full-byte/SHA archive verification                                                    | 14 archive/metadata objects (98,776,740 bytes) are included in the CPU delivery package                      |

Model delivery means the uploader's original full-byte readback receipt is accepted and live Azure size/verified-SHA metadata agrees; the historical refresh does not redownload the 231 GB payload. New recovery delivery must perform complete Azure SHA readback. Existing source files and earlier deliveries are retained.

The CPU recovery package stages verified archives on worker-local disk, compresses new state losslessly, checks the restored bytes and SHA, and uses immutable Azure names. Four uploads may run in parallel after local staging. The shared preparation budget remains at two pools and sixteen source streams; the new smoke jobs retain their preparation reservations through post-training checkpoint staging. A queued job or completed packaging receipt does not count as delivered data.

The scientific launch commits remain `79a9203da45b1bfd79bf597c1824634413a5477f` for SMA-67 and `15b043a2c4a936b1ca3f25e2a4040485caf46239` for SMA-68. Launch and delivery record updates change no model, trainer, seed, batch shape or scientific arm. The new jobs use seed 42, four H100s per run, 64k tokens per step and the approved 22,667-step horizon.

SMA-66's [paired readout](https://github.com/leo1oel/small-vlm/blob/64f8d5cb0652e012b822cb1064e4417b1a20d8fb/experiments/2026-11-07-thesis-controls/results/paired-a22/readout.md) uses one training seed and existing judge pass 1. Its data delivery and scientific interpretation remain distinguishable.
