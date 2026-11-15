## Scores

| Model | POPE AUROC, image only | POPE AUROC, image only, no period | SugarCrepe accuracy (pooled) | SugarCrepe accuracy (pooled), no period | rows |
| --- | ---: | ---: | ---: | ---: | --- |
| N-none | 0.6132 | 0.6500 | 0.7457 | 0.7098 | `experiments/2026-11-15-pope-period-free/results/n-none-s42` (rescored here) |
| X-none | 0.6012 | 0.6469 | 0.7433 | 0.7042 | `experiments/2026-11-15-pope-period-free/results/x-none-s42` (rescored here) |
| N-dist | 0.6644 | 0.7030 | 0.7568 | 0.7211 | `experiments/2026-11-09-paper-smallchecks/results/n-dist-s42` |
| X-dist | 0.6650 | 0.7217 | 0.7924 | 0.7524 | `experiments/2026-11-09-paper-smallchecks/results/x-dist-s42` |
| R-CE | 0.6799 | 0.7128 | 0.7653 | 0.7237 | `experiments/2026-11-15-pope-period-free/results/n-reader-s42` (rescored here) |
| R-JOINT | 0.6741 | 0.7109 | 0.7633 | 0.7252 | `experiments/2026-11-15-pope-period-free/results/n-reader-joint-s42` (rescored here) |
| R-SEP | 0.6773 | 0.7140 | 0.7786 | 0.7363 | `experiments/2026-11-09-paper-smallchecks/results/n-reader-sep-s42` |
| S, two-pass | 0.6674 | 0.7196 | 0.7910 | 0.7472 | `experiments/2026-11-09-paper-smallchecks/results/n-selfdistill-s42-twopass` |
| S-own, two-pass | 0.6703 | 0.7220 | 0.7898 | 0.7473 | `experiments/2026-11-09-paper-smallchecks/results/n-selfdistill-own-s42-twopass` |
| P, two-pass | 0.6627 | 0.7214 | 0.7972 | 0.7566 | `experiments/2026-11-10-sma65-tillicum-readout/results/n-twopass-s42-twopass` |
| P+R, two-pass | 0.6569 | 0.7094 | 0.7639 | 0.7260 | `experiments/2026-11-10-sma65-tillicum-readout/results/n-twopass-sep-s42-twopass` |
| P+SEP, two-pass | 0.6612 | 0.7065 | 0.7789 | 0.7390 | `experiments/2026-11-15-pope-period-free/results/n-twopass-rsep-s42-twopass` (rescored here) |
| P-none, two-pass | 0.5971 | 0.6409 | 0.7369 | 0.6990 | `experiments/2026-11-15-pope-period-free/results/n-none-twopass-s42-twopass` (rescored here) |
| Arm L (K = 3) | 0.6629 | 0.7206 | 0.7970 | 0.7573 | `experiments/2026-11-11-recursive-encoder/results/tier-a` |
| SMA-68 M | 0.6479 | 0.6931 | 0.7478 | 0.7112 | `experiments/2026-11-10-midswitch-arm/results/n-midswitch-s42` |
| N-dist, Tillicum anchor | 0.6606 | 0.7020 | 0.7590 | 0.7188 | `experiments/2026-11-10-midswitch-arm/results/n-dist-tillicum-s42` |
| SMA-67 A, two-pass | 0.6830 | 0.7241 | 0.7894 | 0.7504 | `experiments/2026-11-10-p-early-read-arms/results/n-twopass-cut14-s42-twopass` |
| SMA-67 M, two-pass | 0.6863 | 0.7277 | 0.7651 | 0.7332 | `experiments/2026-11-10-p-early-read-arms/results/n-twopass-insert14-s42-twopass` |

## POPE AUROC, image only: paired contrasts (B - A, 95% CI, 2000 draws, margin 0.01)

| B - A | with period | without period | verdict flips |
| --- | --- | --- | --- |
| X-dist - N-dist | +0.0005 [-0.0066, +0.0080] matches | +0.0187 [+0.0114, +0.0260] better | **yes** |
| R-SEP - N-dist | +0.0129 [+0.0061, +0.0195] better | +0.0110 [+0.0053, +0.0164] better | no |
| R-JOINT - N-dist | +0.0097 [+0.0029, +0.0160] matches | +0.0079 [+0.0020, +0.0139] matches | no |
| R-CE - N-dist | +0.0154 [+0.0088, +0.0218] better | +0.0098 [+0.0039, +0.0156] matches | **yes** |
| R-SEP - R-JOINT | +0.0032 [-0.0017, +0.0085] matches | +0.0031 [-0.0013, +0.0074] matches | no |
| P, two-pass - N-dist | -0.0018 [-0.0090, +0.0053] matches | +0.0184 [+0.0117, +0.0252] better | **yes** |
| P, two-pass - X-dist | -0.0023 [-0.0061, +0.0014] matches | -0.0003 [-0.0036, +0.0030] matches | no |
| P+SEP, two-pass - P, two-pass | -0.0015 [-0.0068, +0.0037] matches | -0.0149 [-0.0198, -0.0100] worse | **yes** |
| P-none, two-pass - N-none | -0.0162 [-0.0229, -0.0093] worse | -0.0091 [-0.0152, -0.0031] unresolved | **yes** |
| X-none - N-none | -0.0120 [-0.0174, -0.0067] worse | -0.0031 [-0.0079, +0.0019] matches | **yes** |
| SMA-68 M - N-dist | -0.0165 [-0.0225, -0.0108] worse | -0.0099 [-0.0152, -0.0046] unresolved | **yes** |
| SMA-68 M - N-dist, Tillicum anchor | -0.0127 [-0.0186, -0.0070] worse | -0.0089 [-0.0142, -0.0036] unresolved | **yes** |
| Arm L (K = 3) - P, two-pass | +0.0003 [-0.0026, +0.0029] matches | -0.0008 [-0.0033, +0.0016] matches | no |
| SMA-67 A, two-pass - P, two-pass | +0.0203 [+0.0159, +0.0250] better | +0.0028 [-0.0004, +0.0063] matches | **yes** |
| SMA-67 M, two-pass - P, two-pass | +0.0236 [+0.0189, +0.0284] better | +0.0063 [+0.0021, +0.0106] matches | **yes** |

## SugarCrepe accuracy (pooled): paired contrasts (B - A, 95% CI, 10000 draws, margin 0.01)

| B - A | with period | without period | verdict flips |
| --- | --- | --- | --- |
| X-dist - N-dist | +0.0357 [+0.0278, +0.0435] better | +0.0313 [+0.0238, +0.0387] better | no |
| R-SEP - N-dist | +0.0218 [+0.0152, +0.0284] better | +0.0152 [+0.0089, +0.0217] better | no |
| R-JOINT - N-dist | +0.0065 [+0.0003, +0.0128] matches | +0.0041 [-0.0017, +0.0103] matches | no |
| R-CE - N-dist | +0.0085 [+0.0024, +0.0146] matches | +0.0027 [-0.0032, +0.0087] matches | no |
| R-SEP - R-JOINT | +0.0153 [+0.0093, +0.0213] better | +0.0111 [+0.0052, +0.0168] better | no |
| P, two-pass - N-dist | +0.0405 [+0.0328, +0.0481] better | +0.0355 [+0.0281, +0.0430] better | no |
| P, two-pass - X-dist | +0.0048 [+0.0000, +0.0097] matches | +0.0043 [-0.0004, +0.0091] matches | no |
| P+SEP, two-pass - P, two-pass | -0.0184 [-0.0256, -0.0111] worse | -0.0176 [-0.0248, -0.0103] worse | no |
| P-none, two-pass - N-none | -0.0088 [-0.0153, -0.0020] unresolved | -0.0108 [-0.0173, -0.0041] worse | **yes** |
| X-none - N-none | -0.0024 [-0.0079, +0.0032] matches | -0.0056 [-0.0109, -0.0004] unresolved | **yes** |
| SMA-68 M - N-dist | -0.0089 [-0.0149, -0.0031] unresolved | -0.0099 [-0.0156, -0.0041] unresolved | no |
| SMA-68 M - N-dist, Tillicum anchor | -0.0112 [-0.0169, -0.0053] worse | -0.0076 [-0.0133, -0.0019] unresolved | **yes** |
| Arm L (K = 3) - P, two-pass | -0.0003 [-0.0040, +0.0036] matches | +0.0007 [-0.0032, +0.0045] matches | no |
| SMA-67 A, two-pass - P, two-pass | -0.0079 [-0.0146, -0.0009] unresolved | -0.0063 [-0.0126, +0.0001] unresolved | no |
| SMA-67 M, two-pass - P, two-pass | -0.0321 [-0.0391, -0.0249] worse | -0.0234 [-0.0302, -0.0165] worse | no |

## Anchor: rescored rows against committed rows of the same checkpoint

- N-dist, pope (9000/9000 shared): logp_image max |d| 3.81e-06 (8887 identical), score 0.6644 vs committed 0.6644; logp_image_no_period max |d| 3.81e-06 (8887 identical), score 0.7030 vs committed 0.7030
- N-none, pope (9000/9000 shared): logp_image max |d| 3.81e-06 (8758 identical), score 0.6132 vs committed 0.6132
- N-none, sugarcrepe (7511/7511 shared): correct max |d| 0.00e+00 (7511 identical), score 0.7457 vs committed 0.7457
- X-none, pope (9000/9000 shared): logp_image max |d| 4.84e-01 (6206 identical), score 0.6012 vs committed 0.6009
- X-none, sugarcrepe (7511/7511 shared): correct max |d| 1.00e+00 (7492 identical), score 0.7433 vs committed 0.7434
- R-CE, pope (9000/9000 shared): logp_image max |d| 7.63e-06 (8789 identical), score 0.6799 vs committed 0.6799
- R-CE, sugarcrepe (7511/7511 shared): correct max |d| 0.00e+00 (7511 identical), score 0.7653 vs committed 0.7653
- R-JOINT, pope (9000/9000 shared): logp_image max |d| 3.81e-06 (8779 identical), score 0.6741 vs committed 0.6741
- R-JOINT, sugarcrepe (7511/7511 shared): correct max |d| 0.00e+00 (7511 identical), score 0.7633 vs committed 0.7633
- P+SEP, two-pass, pope (9000/9000 shared): logp_image max |d| 3.81e-06 (8774 identical), score 0.6612 vs committed 0.6612
- P+SEP, two-pass, sugarcrepe (7511/7511 shared): correct max |d| 0.00e+00 (7511 identical), score 0.7789 vs committed 0.7789
- P-none, two-pass, pope (9000/9000 shared): logp_image max |d| 3.81e-06 (8762 identical), score 0.5971 vs committed 0.5971
- P-none, two-pass, sugarcrepe (7511/7511 shared): correct max |d| 0.00e+00 (7511 identical), score 0.7369 vs committed 0.7369
