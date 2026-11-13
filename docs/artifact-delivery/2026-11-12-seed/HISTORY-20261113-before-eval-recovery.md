# Seed Azure delivery closeout

All three SMA-67/68 formal runs completed 22,667 steps. Historical recovery and SMA-66 delivery are complete; the new-arm post-training outputs remain in progress under the owner-defined Azure-plus-PR criterion.

## Current verified state

| Scope | State | Remaining work |
| --- | --- | --- |
| Historical models | 65 checkpoints / 620 files verified in the recorded audit | None |
| SMA-65 | Models, public results and shared recovery delivered | None |
| SMA-66 / #102 | 15 checkpoints / 150 model files, all 16 prescribed output parts and shared recovery delivered | None |
| SMA-67 / #115 | Both 22,667-step runs and both final GPU evaluations passed; 10 checkpoints / 100 model files delivered | Two submitted CPU judges, output/recovery archives, audit and final PR records |
| SMA-68 / #114 | The recovered run completed 22,667 steps | Submitted final GPU evaluation and model return, then judge, output/recovery archives, audit and final PR records |
| Historical / SMA-65 / SMA-66 recovery | 622,266,311,898 payload bytes; 1,129 payloads plus four metadata objects; full Azure byte/SHA and restoration verification passed | None; recorded in PR #116 |

## Remaining queue

1. Complete one original 300-image CAPEval judge pass for each SMA-67 arm.
2. Complete SMA-68 final evaluation, one CAPEval judge pass and five-checkpoint return.
3. Archive all eligible retained SMA-67/68 outputs and recovery states, verify full Azure coverage, and publish final results to #115/#114.
4. Mark #116 complete after those final delivery audits and PR records pass.

The judge preparation failure used four unrelated SMA-66 files absent from the pinned SMA-67 commit. The corrected packages use each experiment's approved evaluation sources plus exact judge dependencies. Both SMA-67 judge jobs and SMA-68 post-training jobs have native submission receipts. Controller a08 is active and isolates preparation failures to the affected arm without replaying uncertain submissions. The scientific heads, arms, seed, evaluation counts and resource allocations are unchanged.

[Current machine-readable status](index.json), [bound public evidence](posttrain-progress-20261113/), [recovery audit](recovery-delivery-a01/audit.json.gz), and [previous dated snapshot](HISTORY-20261113-before-posttrain.md). Merge, W&B sync and separate scientific acceptance are not delivery requirements.
