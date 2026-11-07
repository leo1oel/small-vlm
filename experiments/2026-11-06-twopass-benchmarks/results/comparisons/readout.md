### Reproduction anchor (rerun minus committed)

| Comparator | Metric | Committed | Rerun | Difference | Passes |
| --- | --- | ---: | ---: | ---: | --- |
| n-dist-s42 | coco1000.caption_token.gap_shuffled | 0.7626 | 0.7626 | +0.0000 | yes |
| n-dist-s42 | coco1000.caption_token.gap_blank | 1.3321 | 1.3321 | +0.0000 | yes |
| n-dist-s42 | coco1000.caption_token.nll_correct | 4.8627 | 4.8627 | +0.0000 | yes |
| n-dist-s42 | recap256.gap_shuffled | 0.2512 | 0.2512 | -0.0000 | yes |
| n-dist-s42 | recap256.gap_text_only | 0.1737 | 0.1737 | +0.0000 | yes |
| n-dist-s42 | capeval.C | 41.0937 | 41.4835 | +0.3898 | yes |
| n-dist-s42 | capeval.P | 40.5609 | 41.0137 | +0.4528 | yes |
| n-dist-s42 | pope.adversarial.auroc_llr | 0.6103 | 0.6104 | +0.0001 | yes |
| n-dist-s42 | pope.all.auroc_llr | 0.6806 | 0.6804 | -0.0002 | yes |
| n-dist-s42 | pope.adversarial.auroc_logp_image | 0.6003 | 0.6000 | -0.0003 | yes |
| n-dist-s42 | pope.all.auroc_logp_image | 0.6646 | 0.6644 | -0.0002 | yes |
| n-dist-s42 | sugarcrepe.all.accuracy | 0.7561 | 0.7568 | +0.0007 | yes |
| n-dist-s42 | imagenet100_zeroshot.top1 | 0.1670 | 0.1700 | +0.0030 | NO |
| n-dist-s42 | centroid_probe.best_layer | 0.5116 | 0.5116 | +0.0000 | yes |
| x-dist-s42 | coco1000.caption_token.gap_shuffled | 1.1017 | 1.1017 | +0.0000 | yes |
| x-dist-s42 | coco1000.caption_token.gap_blank | 0.5991 | 0.5991 | +0.0000 | yes |
| x-dist-s42 | coco1000.caption_token.nll_correct | 4.5656 | 4.5656 | +0.0000 | yes |
| x-dist-s42 | recap256.gap_shuffled | 0.3029 | 0.3029 | +0.0000 | yes |
| x-dist-s42 | recap256.gap_text_only | 0.2250 | 0.2250 | +0.0000 | yes |
| x-dist-s42 | capeval.C | 44.8936 | 46.7869 | +1.8933 | yes |
| x-dist-s42 | capeval.P | 47.4735 | 45.5623 | -1.9113 | yes |
| x-dist-s42 | pope.adversarial.auroc_llr | 0.6137 | 0.6132 | -0.0005 | yes |
| x-dist-s42 | pope.all.auroc_llr | 0.6746 | 0.6736 | -0.0010 | NO |
| x-dist-s42 | pope.adversarial.auroc_logp_image | 0.5990 | 0.5992 | +0.0002 | yes |
| x-dist-s42 | pope.all.auroc_logp_image | 0.6648 | 0.6648 | +0.0001 | yes |
| x-dist-s42 | sugarcrepe.all.accuracy | 0.7904 | 0.7927 | +0.0023 | NO |
| x-dist-s42 | imagenet100_zeroshot.top1 | 0.2090 | 0.2110 | +0.0020 | NO |
| x-dist-s42 | centroid_probe.best_layer | 0.6812 | 0.6812 | +0.0000 | yes |
| n-selfdistill-s42 | coco1000.caption_token.gap_shuffled | 0.8275 | 0.8275 | +0.0000 | yes |
| n-selfdistill-s42 | coco1000.caption_token.gap_blank | 1.0888 | 1.0888 | +0.0000 | yes |
| n-selfdistill-s42 | coco1000.caption_token.nll_correct | 4.8230 | 4.8230 | +0.0000 | yes |
| n-selfdistill-s42 | recap256.gap_shuffled | 0.2268 | 0.2268 | +0.0000 | yes |
| n-selfdistill-s42 | recap256.gap_text_only | 0.1637 | 0.1637 | +0.0000 | yes |
| n-selfdistill-s42 | capeval.C | 40.9845 | 40.9043 | -0.0802 | yes |
| n-selfdistill-s42 | capeval.P | 41.3256 | 40.5361 | -0.7896 | yes |
| n-selfdistill-s42 | pope.adversarial.auroc_llr | 0.6547 | 0.6549 | +0.0002 | yes |
| n-selfdistill-s42 | pope.all.auroc_llr | 0.7115 | 0.7115 | +0.0000 | yes |
| n-selfdistill-s42 | pope.adversarial.auroc_logp_image | 0.6089 | 0.6090 | +0.0002 | yes |
| n-selfdistill-s42 | pope.all.auroc_logp_image | 0.6761 | 0.6763 | +0.0002 | yes |
| n-selfdistill-s42 | sugarcrepe.all.accuracy | 0.7576 | 0.7568 | -0.0008 | yes |
| n-selfdistill-s42 | imagenet100_zeroshot.top1 | 0.1830 | 0.1870 | +0.0040 | NO |
| n-selfdistill-s42 | centroid_probe.best_layer | 0.6178 | 0.6178 | +0.0000 | yes |
| n-selfdistill-own-s42 | coco1000.caption_token.gap_shuffled | 0.8322 | 0.8322 | +0.0000 | yes |
| n-selfdistill-own-s42 | coco1000.caption_token.gap_blank | 1.1440 | 1.1440 | +0.0000 | yes |
| n-selfdistill-own-s42 | coco1000.caption_token.nll_correct | 4.8089 | 4.8089 | +0.0000 | yes |
| n-selfdistill-own-s42 | recap256.gap_shuffled | 0.2287 | 0.2287 | -0.0000 | yes |
| n-selfdistill-own-s42 | recap256.gap_text_only | 0.1626 | 0.1626 | -0.0000 | yes |
| n-selfdistill-own-s42 | capeval.C | 42.9736 | 43.3144 | +0.3408 | yes |
| n-selfdistill-own-s42 | capeval.P | 39.5904 | 37.5950 | -1.9954 | yes |
| n-selfdistill-own-s42 | pope.adversarial.auroc_llr | 0.5710 | 0.5701 | -0.0009 | yes |
| n-selfdistill-own-s42 | pope.all.auroc_llr | 0.6506 | 0.6502 | -0.0004 | yes |
| n-selfdistill-own-s42 | pope.adversarial.auroc_logp_image | 0.6110 | 0.6105 | -0.0005 | yes |
| n-selfdistill-own-s42 | pope.all.auroc_logp_image | 0.6794 | 0.6791 | -0.0003 | yes |
| n-selfdistill-own-s42 | pope.adversarial.auroc_llr_text | 0.6982 | 0.6979 | -0.0004 | yes |
| n-selfdistill-own-s42 | pope.all.auroc_llr_text | 0.7678 | 0.7676 | -0.0002 | yes |
| n-selfdistill-own-s42 | sugarcrepe.all.accuracy | 0.7577 | 0.7576 | -0.0001 | yes |
| n-selfdistill-own-s42 | imagenet100_zeroshot.top1 | 0.1900 | 0.1860 | -0.0040 | NO |
| n-selfdistill-own-s42 | centroid_probe.best_layer | 0.6192 | 0.6192 | +0.0000 | yes |

### n-selfdistill-s42-twopass

| Benchmark | Two-pass - X-dist | Two-pass - single | Fraction of N-to-X closed |
| --- | --- | --- | ---: |
| COCO-1000 caption NLL | +0.0911 [+0.0770, +0.1055] worse | -0.1663 [-0.1920, -0.1402] better | 0.69 |
| COCO-1000 shuffled gap | -0.0658 [-0.0849, -0.0468] worse | +0.2084 [+0.1829, +0.2330] better | 0.81 |
| COCO-1000 blank gap | +0.0600 [+0.0186, +0.1023] diagnostic | -0.4297 [-0.4853, -0.3724] diagnostic |  |
| ReCap-256 NLL | +0.0133 [+0.0116, +0.0151] worse | -0.0174 [-0.0190, -0.0157] better | 0.56 |
| ReCap-256 shuffled gap | -0.0429 [-0.0464, -0.0395] worse | +0.0332 [+0.0302, +0.0363] better | 0.17 |
| ReCap-256 gray gap | -0.5046 [-0.5162, -0.4931] diagnostic | -0.0525 [-0.0564, -0.0487] diagnostic |  |
| CAPEval C (pp) | -2.4301 [-4.8299, +0.0412] unresolved | +3.4525 [+0.9971, +5.8748] better | 0.54 |
| CAPEval P (pp) | -2.2378 [-4.9935, +0.5131] unresolved | +2.7884 [+0.0340, +5.4497] better | 0.51 |
| POPE AUROC, gray-referenced | +0.0412 [+0.0312, +0.0510] better | +0.0032 [-0.0042, +0.0109] matches |  |
| POPE AUROC, image only | +0.0025 [-0.0024, +0.0070] matches | -0.0090 [-0.0137, -0.0040] unresolved |  |
| POPE AUROC, text-referenced | +0.0261 [+0.0193, +0.0328] better | -0.0083 [-0.0133, -0.0028] unresolved |  |
| SugarCrepe accuracy (pooled) | -0.0017 [-0.0072, +0.0037] matches | +0.0342 [+0.0272, +0.0413] better | 0.95 |
| ImageNet-100 zero-shot top-1 | -0.0530 [-0.0700, -0.0370] worse | -0.0290 [-0.0470, -0.0120] worse | -0.29 |

### n-selfdistill-own-s42-twopass

| Benchmark | Two-pass - X-dist | Two-pass - single | Fraction of N-to-X closed |
| --- | --- | --- | ---: |
| COCO-1000 caption NLL | +0.0931 [+0.0787, +0.1076] worse | -0.1502 [-0.1750, -0.1255] better | 0.69 |
| COCO-1000 shuffled gap | -0.0583 [-0.0780, -0.0391] worse | +0.2112 [+0.1858, +0.2360] better | 0.83 |
| COCO-1000 blank gap | +0.2956 [+0.2641, +0.3281] diagnostic | -0.2493 [-0.2999, -0.1992] diagnostic |  |
| ReCap-256 NLL | +0.0126 [+0.0109, +0.0143] worse | -0.0176 [-0.0192, -0.0160] better | 0.58 |
| ReCap-256 shuffled gap | -0.0411 [-0.0445, -0.0378] worse | +0.0331 [+0.0301, +0.0362] better | 0.21 |
| ReCap-256 gray gap | +0.0454 [+0.0405, +0.0501] diagnostic | +0.4761 [+0.4662, +0.4863] diagnostic |  |
| CAPEval C (pp) | -2.3677 [-4.8475, +0.1871] unresolved | +1.1048 [-1.5464, +3.7769] matches | 0.55 |
| CAPEval P (pp) | -3.5031 [-6.2498, -0.7998] worse | +4.4642 [+1.6354, +7.4067] better | 0.23 |
| POPE AUROC, gray-referenced | +0.0110 [+0.0033, +0.0186] better | +0.0344 [+0.0234, +0.0457] better |  |
| POPE AUROC, image only | +0.0055 [+0.0005, +0.0100] matches | -0.0088 [-0.0136, -0.0036] unresolved |  |
| POPE AUROC, text-referenced | +0.0264 [+0.0200, +0.0332] better | -0.0072 [-0.0126, -0.0018] unresolved |  |
| SugarCrepe accuracy (pooled) | -0.0029 [-0.0084, +0.0027] matches | +0.0322 [+0.0253, +0.0391] better | 0.92 |
| ImageNet-100 zero-shot top-1 | -0.0350 [-0.0520, -0.0180] worse | -0.0100 [-0.0270, +0.0070] unresolved | 0.15 |

S-own two-pass - S two-pass:

| Benchmark | Difference |
| --- | --- |
| COCO-1000 caption NLL | +0.0020 [-0.0033, +0.0072] matches |
| COCO-1000 shuffled gap | +0.0075 [+0.0010, +0.0142] matches |
| COCO-1000 blank gap | +0.2356 [+0.1903, +0.2796] diagnostic |
| ReCap-256 NLL | -0.0007 [-0.0012, -0.0002] matches |
| ReCap-256 shuffled gap | +0.0019 [+0.0012, +0.0026] matches |
| ReCap-256 gray gap | +0.5499 [+0.5392, +0.5609] diagnostic |
| CAPEval C (pp) | +0.0624 [-2.4578, +2.6034] unresolved |
| CAPEval P (pp) | -1.2653 [-4.0595, +1.5749] unresolved |
| POPE AUROC, gray-referenced | -0.0301 [-0.0387, -0.0217] worse |
| POPE AUROC, image only | +0.0029 [+0.0012, +0.0047] matches |
| POPE AUROC, text-referenced | +0.0002 [-0.0018, +0.0023] matches |
| SugarCrepe accuracy (pooled) | -0.0012 [-0.0047, +0.0023] matches |
| ImageNet-100 zero-shot top-1 | +0.0180 [+0.0070, +0.0290] matches |

