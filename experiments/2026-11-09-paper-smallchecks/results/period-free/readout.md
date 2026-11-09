| Arm | SugarCrepe accuracy (pooled) | SugarCrepe accuracy (pooled), no period | POPE AUROC, gray-referenced | POPE AUROC, gray-referenced, no period | POPE AUROC, image only | POPE AUROC, image only, no period | POPE AUROC, text-referenced | POPE AUROC, text-referenced, no period |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N-dist | 0.7568 | 0.7211 | 0.6804 | 0.7032 | 0.6644 | 0.7030 | 0.7389 | 0.7418 |
| S, two-pass | 0.7910 | 0.7472 | 0.7148 | 0.7497 | 0.6674 | 0.7196 | 0.7601 | 0.7670 |
| S-own, two-pass | 0.7898 | 0.7473 | 0.6846 | 0.7307 | 0.6703 | 0.7220 | 0.7604 | 0.7681 |
| R-SEP | 0.7786 | 0.7363 | 0.6952 | 0.7237 | 0.6773 | 0.7140 | 0.7533 | 0.7609 |
| X-dist | 0.7924 | 0.7524 | 0.6737 | 0.7322 | 0.6650 | 0.7217 | 0.7341 | 0.7613 |

Minus X-dist (paired 95% CI, margin 0.01):

| Arm | SugarCrepe accuracy (pooled) | SugarCrepe accuracy (pooled), no period | POPE AUROC, gray-referenced | POPE AUROC, gray-referenced, no period | POPE AUROC, image only | POPE AUROC, image only, no period | POPE AUROC, text-referenced | POPE AUROC, text-referenced, no period |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N-dist | -0.0357 [-0.0435, -0.0278] worse | -0.0313 [-0.0387, -0.0238] worse | +0.0067 [-0.0039, +0.0175] matches | -0.0290 [-0.0385, -0.0193] worse | -0.0005 [-0.0080, +0.0066] matches | -0.0187 [-0.0260, -0.0114] worse | +0.0048 [-0.0042, +0.0141] matches | -0.0195 [-0.0280, -0.0109] worse |
| S, two-pass | -0.0015 [-0.0069, +0.0040] matches | -0.0052 [-0.0105, +0.0003] unresolved | +0.0411 [+0.0311, +0.0509] better | +0.0175 [+0.0090, +0.0251] better | +0.0024 [-0.0025, +0.0069] matches | -0.0021 [-0.0063, +0.0021] matches | +0.0260 [+0.0192, +0.0328] better | +0.0057 [+0.0003, +0.0112] matches |
| S-own, two-pass | -0.0027 [-0.0083, +0.0028] matches | -0.0051 [-0.0103, +0.0004] unresolved | +0.0109 [+0.0031, +0.0184] better | -0.0015 [-0.0097, +0.0059] matches | +0.0053 [+0.0005, +0.0099] matches | +0.0003 [-0.0038, +0.0045] matches | +0.0263 [+0.0198, +0.0331] better | +0.0067 [+0.0013, +0.0121] matches |
| R-SEP | -0.0138 [-0.0216, -0.0063] worse | -0.0161 [-0.0234, -0.0087] worse | +0.0215 [+0.0101, +0.0332] better | -0.0085 [-0.0185, +0.0008] unresolved | +0.0124 [+0.0050, +0.0191] better | -0.0076 [-0.0140, -0.0016] unresolved | +0.0192 [+0.0101, +0.0286] better | -0.0004 [-0.0086, +0.0079] matches |

SugarCrepe pooled accuracy by period pattern (with -> without the period):

- N-dist: both end in a period (n=6105): 0.7677 -> 0.7794; neither ends in a period (n=22): 0.9091 -> 0.9091; only the negative ends in a period (n=1384): 0.7059 -> 0.4610
- S, two-pass: both end in a period (n=6105): 0.8007 -> 0.8093; neither ends in a period (n=22): 0.9545 -> 0.9545; only the negative ends in a period (n=1384): 0.7457 -> 0.4697
- S-own, two-pass: both end in a period (n=6105): 0.8029 -> 0.8110; neither ends in a period (n=22): 0.9545 -> 0.9545; only the negative ends in a period (n=1384): 0.7290 -> 0.4632
- R-SEP: both end in a period (n=6105): 0.7799 -> 0.7877; neither ends in a period (n=22): 0.8636 -> 0.8636; only the negative ends in a period (n=1384): 0.7717 -> 0.5072
- X-dist: both end in a period (n=6105): 0.8087 -> 0.8134; neither ends in a period (n=22): 1.0000 -> 1.0000; only the negative ends in a period (n=1384): 0.7175 -> 0.4790

SugarCrepe accuracy minus X-dist on the pairs where both end in a period (paired 95% CI, margin 0.01):

- N-dist (n=6105): with period -0.0410 [-0.0496, -0.0324] worse; no period -0.0341 [-0.0423, -0.0260] worse
- S, two-pass (n=6105): with period -0.0080 [-0.0139, -0.0021] unresolved; no period -0.0041 [-0.0100, +0.0016] matches
- S-own, two-pass (n=6105): with period -0.0057 [-0.0116, +0.0003] unresolved; no period -0.0025 [-0.0084, +0.0033] matches
- R-SEP (n=6105): with period -0.0288 [-0.0375, -0.0203] worse; no period -0.0257 [-0.0339, -0.0175] worse

Anchor (with-period rows against the committed rows):

- N-dist vs `experiments/2026-11-06-twopass-benchmarks/results/n-dist-s42/likelihood`: sugarcrepe 7511/7511 shared, logp_positive max |d| 0.00e+00 (7511 identical), logp_negative max |d| 1.53e-05 (7502 identical), correct max |d| 0.00e+00 (7511 identical); pope 9000/9000 shared, logp_image max |d| 3.81e-06 (8904 identical), llr max |d| 7.63e-06 (8777 identical), llr_text max |d| 1.38e-01 (8740 identical)
- S, two-pass vs `experiments/2026-11-06-twopass-benchmarks/results/n-selfdistill-s42-twopass/likelihood`: sugarcrepe 7511/7511 shared, logp_positive max |d| 1.53e-05 (7508 identical), logp_negative max |d| 1.53e-05 (7498 identical), correct max |d| 0.00e+00 (7511 identical); pope 9000/9000 shared, logp_image max |d| 7.63e-06 (8860 identical), llr max |d| 7.63e-06 (8826 identical), llr_text max |d| 1.68e-01 (8708 identical)
- S-own, two-pass vs `experiments/2026-11-06-twopass-benchmarks/results/n-selfdistill-own-s42-twopass/likelihood`: sugarcrepe 7511/7511 shared, logp_positive max |d| 0.00e+00 (7511 identical), logp_negative max |d| 4.58e-05 (7491 identical), correct max |d| 0.00e+00 (7511 identical); pope 9000/9000 shared, logp_image max |d| 3.81e-06 (8903 identical), llr max |d| 3.81e-06 (8849 identical), llr_text max |d| 1.54e-01 (8806 identical)
- R-SEP vs `experiments/2026-11-03-reader-variants/results/n-reader-sep-s42/likelihood`: sugarcrepe 7511/7511 shared, logp_positive max |d| 1.39e+00 (3423 identical), logp_negative max |d| 1.28e+00 (6555 identical), correct max |d| 1.00e+00 (7488 identical); pope 9000/9000 shared, logp_image max |d| 5.37e-01 (1999 identical), llr max |d| 6.03e-01 (1979 identical), llr_text max |d| 5.06e-01 (1577 identical)
- X-dist vs `experiments/2026-11-06-twopass-benchmarks/results/x-dist-s42/likelihood`: sugarcrepe 7511/7511 shared, logp_positive max |d| 8.08e-01 (5664 identical), logp_negative max |d| 1.00e+00 (5474 identical), correct max |d| 1.00e+00 (7499 identical); pope 9000/9000 shared, logp_image max |d| 4.68e-01 (5710 identical), llr max |d| 6.32e-01 (5605 identical), llr_text max |d| 4.41e-01 (5541 identical)
