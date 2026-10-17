# COCO-1000 claims on caption tokens

1000 image-reference pairs; paired image-level, eval_stats.py defaults (10,000 draws) bootstrap.
Gaps are shuffled or blank NLL minus correct NLL (nats per token); a claim is about b - a.

## Claims

| Claim | Draft | Metric | b - a | With EOS | Caption tokens | Status |
| --- | --- | --- | --- | --- | --- | --- |
| T2.1 | Table 2: frozen external connection reads the image more than native (+0.235 vs +0.042) | shuffle_gap | t2-external-frozen - t2-native-ffn | +0.557 [+0.521, +0.592] | +0.557 [+0.521, +0.592] | holds |
| T2.2 | Table 2: trained external reads more than native (+0.178 vs +0.042) | shuffle_gap | t2-external-trained - t2-native-ffn | +0.410 [+0.376, +0.443] | +0.410 [+0.376, +0.443] | holds |
| T2.3 | Table 2: frozen external above trained external (+0.235 vs +0.178) | shuffle_gap | t2-external-frozen - t2-external-trained | +0.147 [+0.128, +0.167] | +0.147 [+0.128, +0.167] | holds |
| T3.1 | Table 3: learned gains alone do not raise the image gap (0.032 vs 0.031) | shuffle_gap | t3-gains - t3-control | +0.005 [-0.001, +0.011] | +0.007 [+0.000, +0.014] | differs |
| T3.2 | Table 3: separate K/V alone does not raise the image gap (0.029 vs 0.031) | shuffle_gap | t3-kv - t3-control | +0.000 [-0.007, +0.007] | +0.001 [-0.007, +0.008] | holds |
| T3.3 | Table 3: separate W_O raises the image gap (0.317 vs 0.031) | shuffle_gap | t3-o - t3-control | +0.430 [+0.392, +0.467] | +0.479 [+0.438, +0.518] | holds |
| T3.4 | Table 3: separate W_O beats separate K/V | shuffle_gap | t3-o - t3-kv | +0.430 [+0.393, +0.467] | +0.478 [+0.440, +0.517] | holds |
| T3.5 | Table 3: adaptive gating raises the image gap (0.351 vs 0.317) | shuffle_gap | t3-gated - t3-conditional | +0.078 [+0.058, +0.101] | +0.081 [+0.060, +0.106] | holds |
| T3.6 | Supplements: gated reader at or above the matched external on the shuffle gap (+0.040) | shuffle_gap | t3-gated - external-arm-e | +0.040 [-0.001, +0.079] | -0.142 [-0.182, -0.102] | reversed |
| PC.1 | Precision controls: fp32 conditional reader has a larger blank gap than fp32 control (+0.089) | blank_gap | conditional-fp32 - control-fp32 | +0.089 [+0.067, +0.110] | -0.052 [-0.076, -0.029] | reversed |
| PC.2 | Precision controls: fp32 conditional reader has a larger shuffle gap than fp32 control | shuffle_gap | conditional-fp32 - control-fp32 | +0.162 [+0.142, +0.182] | +0.179 [+0.158, +0.201] | holds |
| PC.3 | Precision controls: fp32 control has lower correct-image NLL than bf16_legacy (-0.110) | correct | control-fp32 - control-bf16 | -0.109 [-0.152, -0.069] | +0.072 [+0.028, +0.115] | reversed |
| PC.4 | Precision controls: fp32 control reads the image more than bf16_legacy (shuffle gap) | shuffle_gap | control-fp32 - control-bf16 | +0.531 [+0.494, +0.567] | +0.605 [+0.565, +0.644] | holds |
| PC.5 | Precision controls: fp32 control reads the image more than bf16_legacy (blank gap) | blank_gap | control-fp32 - control-bf16 | +0.566 [+0.527, +0.607] | +0.691 [+0.650, +0.734] | holds |
| PC.6 | Precision controls: fp32 conditional reads the image more than bf16_legacy conditional (shuffle gap) | shuffle_gap | conditional-fp32 - conditional-bf16 | +0.247 [+0.215, +0.279] | +0.290 [+0.257, +0.323] | holds |
| DP.1 | Direct pair: CE + distill reads the image more than CE (shuffle gap) | shuffle_gap | direct-distill - direct-ce | +0.053 [+0.040, +0.066] | +0.060 [+0.046, +0.075] | holds |
| DP.2 | Direct pair: CE + distill reads the image more than CE (blank gap) | blank_gap | direct-distill - direct-ce | +0.279 [+0.261, +0.297] | +0.290 [+0.270, +0.309] | holds |
| R4.1 | Design report section 4: external ARM-E shuffle gap above the fp32 native control (0.830 vs 0.734) | shuffle_gap | external-arm-e - control-fp32 | -0.063 [-0.094, -0.032] | +0.095 [+0.064, +0.124] | holds |
| R4.2 | Design report section 4: fp32 conditional reader shuffle gap above external ARM-E (0.914 vs 0.830) | shuffle_gap | conditional-fp32 - external-arm-e | +0.225 [+0.193, +0.257] | +0.084 [+0.054, +0.116] | holds |
| R4.3 | Design report section 4: distilled native reads more than raw-patch native (fp32 control vs direct CE) | shuffle_gap | control-fp32 - direct-ce | +0.412 [+0.384, +0.440] | +0.474 [+0.443, +0.505] | holds |
| R4.4 | Design report section 4: SigLIP2 features read more than ARM-E features (external arms) | shuffle_gap | external-siglip2 - external-arm-e | +0.497 [+0.463, +0.532] | +0.241 [+0.205, +0.277] | holds |

## Arms

| Arm | NLL c/s/b, with EOS | NLL c/s/b, caption tokens | Shuffle gap, caption tokens | Blank gap, caption tokens | Shuffle gap, with EOS | Blank gap, with EOS | EOS share (correct) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control-fp32: fp32 ARM-E control (continued distillation) | 5.457/6.092/6.499 | 4.839/5.573/6.177 | +0.735 [+0.700, +0.770] | +1.338 [+1.294, +1.385] | +0.636 [+0.604, +0.668] | +1.042 [+1.003, +1.084] | 0.183 |
| conditional-fp32: fp32 ARM-E conditional reader | 5.442/6.239/6.573 | 4.780/5.694/6.066 | +0.914 [+0.876, +0.952] | +1.286 [+1.241, +1.331] | +0.798 [+0.763, +0.833] | +1.131 [+1.091, +1.173] | 0.190 |
| control-bf16: bf16_legacy ARM-E control | 5.566/5.671/6.042 | 4.767/4.896/5.414 | +0.130 [+0.103, +0.158] | +0.647 [+0.598, +0.694] | +0.105 [+0.080, +0.132] | +0.476 [+0.430, +0.520] | 0.211 |
| conditional-bf16: bf16_legacy ARM-E conditional reader | 5.343/5.894/6.245 | 4.609/5.232/5.575 | +0.624 [+0.585, +0.664] | +0.966 [+0.917, +1.016] | +0.551 [+0.515, +0.588] | +0.902 [+0.855, +0.949] | 0.205 |
| direct-ce: fp32 direct native, CE | 5.586/5.810/6.136 | 4.958/5.219/5.609 | +0.261 [+0.241, +0.282] | +0.651 [+0.624, +0.679] | +0.224 [+0.206, +0.243] | +0.550 [+0.525, +0.576] | 0.182 |
| direct-distill: fp32 direct native, CE + distill | 5.531/5.808/6.360 | 4.921/5.243/5.862 | +0.322 [+0.300, +0.345] | +0.941 [+0.908, +0.975] | +0.277 [+0.257, +0.298] | +0.829 [+0.798, +0.861] | 0.180 |
| external-arm-e: external ARM-E encoder (Table 3 external; tower fp32, LM bf16) | 5.337/5.911/5.363 | 4.478/5.308/5.254 | +0.829 [+0.795, +0.865] | +0.776 [+0.728, +0.824] | +0.573 [+0.542, +0.606] | +0.026 [-0.023, +0.074] | 0.227 |
| external-siglip2: external SigLIP2-so400m | 4.714/5.784/5.753 | 4.714/5.784/5.753 | +1.070 [+1.027, +1.113] | +1.039 [+1.001, +1.077] | +1.070 [+1.027, +1.113] | +1.039 [+1.001, +1.077] | no EOS target |
| t2-native-ffn: Table 2 native visual FFN (bf16 era) | 5.212/5.286/5.831 | 5.212/5.286/5.831 | +0.075 [+0.052, +0.098] | +0.619 [+0.583, +0.655] | +0.075 [+0.052, +0.098] | +0.619 [+0.583, +0.655] | no EOS target |
| t2-external-frozen: Table 2 frozen external (bf16 era) | 5.059/5.691/5.775 | 5.059/5.691/5.775 | +0.631 [+0.601, +0.663] | +0.716 [+0.672, +0.759] | +0.631 [+0.601, +0.663] | +0.716 [+0.672, +0.759] | no EOS target |
| t2-external-trained: Table 2 trained external (bf16 era) | 5.131/5.615/5.549 | 5.131/5.615/5.549 | +0.484 [+0.457, +0.512] | +0.418 [+0.376, +0.461] | +0.484 [+0.457, +0.512] | +0.418 [+0.376, +0.461] | no EOS target |
| t3-control: Table 3 no reader (bf16 era) | 5.564/5.668/6.072 | 4.765/4.891/5.447 | +0.126 [+0.099, +0.155] | +0.682 [+0.632, +0.730] | +0.103 [+0.078, +0.130] | +0.508 [+0.461, +0.552] | 0.211 |
| t3-gains: Table 3 learned gains only (bf16 era) | 5.564/5.673/6.058 | 4.763/4.897/5.436 | +0.134 [+0.106, +0.162] | +0.673 [+0.623, +0.721] | +0.109 [+0.083, +0.135] | +0.493 [+0.447, +0.538] | 0.211 |
| t3-kv: Table 3 separate K/V only (bf16 era) | 5.560/5.664/6.066 | 4.764/4.890/5.428 | +0.127 [+0.099, +0.155] | +0.664 [+0.614, +0.712] | +0.103 [+0.077, +0.131] | +0.506 [+0.460, +0.551] | 0.210 |
| t3-o: Table 3 separate W_O only (bf16 era) | 5.360/5.893/6.241 | 4.621/5.226/5.572 | +0.605 [+0.560, +0.649] | +0.951 [+0.897, +1.004] | +0.534 [+0.491, +0.574] | +0.881 [+0.829, +0.931] | 0.205 |
| t3-conditional: Table 3 reader without gating (bf16 era) | 5.359/5.894/6.250 | 4.623/5.230/5.577 | +0.606 [+0.563, +0.648] | +0.954 [+0.901, +1.007] | +0.535 [+0.494, +0.574] | +0.891 [+0.840, +0.940] | 0.205 |
| t3-gated: Table 3 adaptive visual reader, query-gated (bf16 era) | 5.300/5.912/6.250 | 4.574/5.261/5.560 | +0.687 [+0.647, +0.729] | +0.986 [+0.933, +1.037] | +0.613 [+0.575, +0.651] | +0.950 [+0.899, +1.000] | 0.205 |
