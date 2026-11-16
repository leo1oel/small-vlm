# E1 read-cut sweep readout

## Read depth: the layer by which half the image benefit is taken, of 28

From the prefix curve (reading cut below the layer), which is the readable one:
the suffix curve is not monotone for a model that reads late, because giving it
the image only in its early layers is worse than giving it no image at all.

| benchmark | N-dist (native, single pass) | X-dist (external tower) | P (two-pass, shared weights; cut in its reading pass) |
| --- | ---: | ---: | ---: |
| COCO-1000 content-token NLL | 24.6 [24.3, 24.9] | 21.4 [20.7, 22.0] | 21.3 [20.7, 22.0] |
| SugarCrepe pooled accuracy, period-free | 17.8 [16.2, 20.1] | 13.0 [10.4, 16.7] | 12.7 [10.3, 15.2] |
| POPE AUROC image-only, period-free | 21.1 [20.7, 21.5] | 24.9 [24.7, 25.1] | 24.6 [24.4, 24.8] |
| POPE AUROC gray-referenced, period-free | 18.0 [17.5, 18.6] | 25.4 [25.2, 25.6] | 25.6 [25.4, 25.7] |

## N-dist (native, single pass)

#### COCO-1000 content-token NLL

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 4.6743 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 4.5051 | -0.1692 [-0.1861, -0.1526] | better than intact | 1.561 [1.467, 1.678] |
| prefix(7) | [0, 7) | 4.4945 | -0.1798 [-0.1969, -0.1631] | better than intact | 1.596 [1.499, 1.717] |
| prefix(10) | [0, 10) | 4.4900 | -0.1843 [-0.2018, -0.1670] | better than intact | 1.611 [1.509, 1.735] |
| prefix(14) | [0, 14) | 4.4751 | -0.1993 [-0.2178, -0.1812] | better than intact | 1.660 [1.551, 1.795] |
| prefix(18) | [0, 18) | 4.5815 | -0.0928 [-0.1161, -0.0699] | better than intact | 1.308 [1.212, 1.427] |
| prefix(21) | [0, 21) | 4.7116 | +0.0372 [+0.0105, +0.0631] | worse than intact | 0.877 [0.809, 0.961] |
| prefix(24) | [0, 24) | 4.7988 | +0.1245 [+0.0958, +0.1530] | worse than intact | 0.587 [0.538, 0.648] |
| suffix(4) | [4, 28) | 5.0028 | +0.3285 [+0.3004, +0.3564] | worse than intact | -0.088 [-0.140, -0.044] |
| suffix(7) | [7, 28) | 5.0025 | +0.3282 [+0.3009, +0.3555] | worse than intact | -0.087 [-0.142, -0.041] |
| suffix(10) | [10, 28) | 4.9635 | +0.2892 [+0.2634, +0.3149] | worse than intact | 0.042 [-0.009, 0.087] |
| suffix(14) | [14, 28) | 4.9531 | +0.2788 [+0.2537, +0.3039] | worse than intact | 0.076 [0.021, 0.126] |
| suffix(18) | [18, 28) | 4.7813 | +0.1069 [+0.0861, +0.1281] | worse than intact | 0.646 [0.592, 0.700] |
| suffix(21) | [21, 28) | 4.6872 | +0.0129 [-0.0054, +0.0314] | unresolved | 0.957 [0.901, 1.019] |
| suffix(24) | [24, 28) | 4.6789 | +0.0046 [-0.0131, +0.0226] | unresolved | 0.985 [0.929, 1.046] |
| full cut | all 28 | 4.9761 | +0.3018 [+0.2703, +0.3327] | worse than intact | -0.000 [-0.000, 0.000] |

Read depth, prefix curve: D20 21.8, D50 24.6 [24.3, 24.9], D80 26.6 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 14.9, D50 17.0 [16.6, 17.3], D80 19.5 of 28 layers.  (curve is NOT monotone; read with care)

#### SugarCrepe pooled accuracy, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7211 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.7173 | -0.0037 [-0.0081, +0.0007] | unresolved | 0.879 [0.750, 1.026] |
| prefix(7) | [0, 7) | 0.7192 | -0.0019 [-0.0064, +0.0027] | unresolved | 0.940 [0.807, 1.099] |
| prefix(10) | [0, 10) | 0.7159 | -0.0052 [-0.0100, -0.0004] | worse than intact | 0.832 [0.693, 0.987] |
| prefix(14) | [0, 14) | 0.7148 | -0.0063 [-0.0114, -0.0009] | worse than intact | 0.797 [0.653, 0.967] |
| prefix(18) | [0, 18) | 0.7051 | -0.0160 [-0.0225, -0.0096] | worse than intact | 0.483 [0.336, 0.640] |
| prefix(21) | [0, 21) | 0.7002 | -0.0209 [-0.0281, -0.0138] | worse than intact | 0.323 [0.193, 0.464] |
| prefix(24) | [0, 24) | 0.6932 | -0.0278 [-0.0354, -0.0204] | worse than intact | 0.099 [-0.017, 0.212] |
| suffix(4) | [4, 28) | 0.6874 | -0.0337 [-0.0413, -0.0261] | worse than intact | -0.091 [-0.262, 0.047] |
| suffix(7) | [7, 28) | 0.6855 | -0.0355 [-0.0430, -0.0281] | worse than intact | -0.151 [-0.349, 0.004] |
| suffix(10) | [10, 28) | 0.6857 | -0.0354 [-0.0427, -0.0281] | worse than intact | -0.147 [-0.363, 0.019] |
| suffix(14) | [14, 28) | 0.6914 | -0.0297 [-0.0367, -0.0225] | worse than intact | 0.039 [-0.157, 0.200] |
| suffix(18) | [18, 28) | 0.7051 | -0.0160 [-0.0218, -0.0100] | worse than intact | 0.483 [0.304, 0.649] |
| suffix(21) | [21, 28) | 0.7096 | -0.0114 [-0.0166, -0.0061] | worse than intact | 0.629 [0.465, 0.790] |
| suffix(24) | [24, 28) | 0.7140 | -0.0071 [-0.0120, -0.0023] | worse than intact | 0.772 [0.622, 0.921] |
| full cut | all 28 | 0.6902 | -0.0309 [-0.0387, -0.0233] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 13.7, D50 17.8 [16.2, 20.1], D80 22.6 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 15.5, D50 18.4 [16.8, 21.5], D80 24.5 of 28 layers.  (curve is NOT monotone; read with care)

#### POPE AUROC image-only, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7030 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.6956 | -0.0074 [-0.0098, -0.0050] | worse than intact | 0.957 [0.943, 0.971] |
| prefix(7) | [0, 7) | 0.6959 | -0.0071 [-0.0097, -0.0044] | worse than intact | 0.959 [0.943, 0.974] |
| prefix(10) | [0, 10) | 0.6996 | -0.0034 [-0.0070, +0.0002] | unresolved | 0.980 [0.959, 1.001] |
| prefix(14) | [0, 14) | 0.6995 | -0.0035 [-0.0079, +0.0009] | unresolved | 0.979 [0.955, 1.005] |
| prefix(18) | [0, 18) | 0.6758 | -0.0272 [-0.0365, -0.0177] | worse than intact | 0.841 [0.796, 0.892] |
| prefix(21) | [0, 21) | 0.6197 | -0.0833 [-0.0955, -0.0716] | worse than intact | 0.512 [0.468, 0.559] |
| prefix(24) | [0, 24) | 0.5595 | -0.1435 [-0.1563, -0.1307] | worse than intact | 0.159 [0.125, 0.191] |
| suffix(4) | [4, 28) | 0.5284 | -0.1745 [-0.1888, -0.1597] | worse than intact | -0.023 [-0.030, -0.017] |
| suffix(7) | [7, 28) | 0.5438 | -0.1592 [-0.1730, -0.1453] | worse than intact | 0.067 [0.053, 0.081] |
| suffix(10) | [10, 28) | 0.5713 | -0.1317 [-0.1441, -0.1193] | worse than intact | 0.228 [0.193, 0.263] |
| suffix(14) | [14, 28) | 0.5772 | -0.1258 [-0.1379, -0.1138] | worse than intact | 0.263 [0.221, 0.304] |
| suffix(18) | [18, 28) | 0.6362 | -0.0668 [-0.0754, -0.0588] | worse than intact | 0.608 [0.566, 0.648] |
| suffix(21) | [21, 28) | 0.6890 | -0.0140 [-0.0187, -0.0094] | worse than intact | 0.918 [0.892, 0.944] |
| suffix(24) | [24, 28) | 0.7095 | +0.0065 [+0.0039, +0.0091] | better than intact | 1.038 [1.022, 1.055] |
| full cut | all 28 | 0.5324 | -0.1706 [-0.1849, -0.1558] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 18.4, D50 21.1 [20.7, 21.5], D80 23.7 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 9.5, D50 16.7 [16.3, 17.2], D80 19.9 of 28 layers.  (curve is NOT monotone; read with care)

#### POPE AUROC gray-referenced, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7032 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.6975 | -0.0057 [-0.0087, -0.0027] | worse than intact | 0.972 [0.957, 0.987] |
| prefix(7) | [0, 7) | 0.6988 | -0.0044 [-0.0078, -0.0013] | worse than intact | 0.978 [0.962, 0.994] |
| prefix(10) | [0, 10) | 0.6897 | -0.0136 [-0.0183, -0.0086] | worse than intact | 0.933 [0.910, 0.956] |
| prefix(14) | [0, 14) | 0.6887 | -0.0145 [-0.0203, -0.0087] | worse than intact | 0.929 [0.901, 0.957] |
| prefix(18) | [0, 18) | 0.6019 | -0.1013 [-0.1170, -0.0863] | worse than intact | 0.502 [0.436, 0.566] |
| prefix(21) | [0, 21) | 0.5389 | -0.1643 [-0.1820, -0.1474] | worse than intact | 0.192 [0.121, 0.262] |
| prefix(24) | [0, 24) | 0.4755 | -0.2277 [-0.2460, -0.2103] | worse than intact | -0.120 [-0.189, -0.053] |
| suffix(4) | [4, 28) | 0.4962 | -0.2070 [-0.2206, -0.1925] | worse than intact | -0.018 [-0.032, -0.004] |
| suffix(7) | [7, 28) | 0.5428 | -0.1604 [-0.1768, -0.1447] | worse than intact | 0.211 [0.166, 0.257] |
| suffix(10) | [10, 28) | 0.5602 | -0.1430 [-0.1600, -0.1259] | worse than intact | 0.296 [0.237, 0.355] |
| suffix(14) | [14, 28) | 0.5791 | -0.1241 [-0.1405, -0.1077] | worse than intact | 0.390 [0.326, 0.451] |
| suffix(18) | [18, 28) | 0.6614 | -0.0418 [-0.0512, -0.0330] | worse than intact | 0.794 [0.750, 0.836] |
| suffix(21) | [21, 28) | 0.7114 | +0.0082 [+0.0032, +0.0131] | better than intact | 1.040 [1.016, 1.066] |
| suffix(24) | [24, 28) | 0.7269 | +0.0237 [+0.0202, +0.0271] | better than intact | 1.117 [1.097, 1.137] |
| full cut | all 28 | 0.4999 | -0.2033 [-0.2162, -0.1891] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 15.2, D50 18.0 [17.5, 18.6], D80 20.9 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 6.9, D50 15.1 [14.5, 15.6], D80 18.1 of 28 layers.  (curve is NOT monotone; read with care)

## X-dist (external tower)

#### COCO-1000 content-token NLL

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 4.3339 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 4.4419 | +0.1080 [+0.0773, +0.1392] | worse than intact | 0.818 [0.777, 0.863] |
| prefix(7) | [0, 7) | 4.4398 | +0.1059 [+0.0749, +0.1375] | worse than intact | 0.822 [0.780, 0.868] |
| prefix(10) | [0, 10) | 4.4255 | +0.0916 [+0.0601, +0.1236] | worse than intact | 0.846 [0.803, 0.893] |
| prefix(14) | [0, 14) | 4.4746 | +0.1407 [+0.1077, +0.1740] | worse than intact | 0.764 [0.723, 0.808] |
| prefix(18) | [0, 18) | 4.5404 | +0.2065 [+0.1726, +0.2411] | worse than intact | 0.653 [0.618, 0.692] |
| prefix(21) | [0, 21) | 4.6220 | +0.2881 [+0.2532, +0.3247] | worse than intact | 0.516 [0.487, 0.547] |
| prefix(24) | [0, 24) | 4.7010 | +0.3671 [+0.3306, +0.4046] | worse than intact | 0.383 [0.361, 0.407] |
| suffix(4) | [4, 28) | 7.5992 | +3.2653 [+3.1906, +3.3384] | worse than intact | -4.487 [-4.820, -4.185] |
| suffix(7) | [7, 28) | 6.6094 | +2.2755 [+2.2089, +2.3428] | worse than intact | -2.824 [-3.042, -2.628] |
| suffix(10) | [10, 28) | 6.0008 | +1.6669 [+1.6033, +1.7291] | worse than intact | -1.801 [-1.951, -1.665] |
| suffix(14) | [14, 28) | 6.5316 | +2.1977 [+2.1340, +2.2613] | worse than intact | -2.693 [-2.910, -2.499] |
| suffix(18) | [18, 28) | 6.2330 | +1.8991 [+1.8394, +1.9596] | worse than intact | -2.191 [-2.398, -2.003] |
| suffix(21) | [21, 28) | 5.7740 | +1.4401 [+1.3931, +1.4885] | worse than intact | -1.420 [-1.591, -1.264] |
| suffix(24) | [24, 28) | 5.3599 | +1.0260 [+0.9865, +1.0655] | worse than intact | -0.724 [-0.859, -0.601] |
| full cut | all 28 | 4.9290 | +0.5951 [+0.5543, +0.6373] | worse than intact | -0.000 [-0.000, 0.000] |

Read depth, prefix curve: D20 11.8, D50 21.4 [20.7, 22.0], D80 25.9 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 26.1, D50 26.8 [26.8, 26.9], D80 27.5 of 28 layers.  (curve is NOT monotone; read with care)

#### SugarCrepe pooled accuracy, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7525 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.7284 | -0.0241 [-0.0312, -0.0173] | worse than intact | 0.634 [0.544, 0.722] |
| prefix(7) | [0, 7) | 0.7257 | -0.0268 [-0.0338, -0.0197] | worse than intact | 0.593 [0.505, 0.682] |
| prefix(10) | [0, 10) | 0.7263 | -0.0262 [-0.0336, -0.0190] | worse than intact | 0.601 [0.515, 0.693] |
| prefix(14) | [0, 14) | 0.7175 | -0.0350 [-0.0427, -0.0276] | worse than intact | 0.468 [0.384, 0.554] |
| prefix(18) | [0, 18) | 0.7132 | -0.0393 [-0.0473, -0.0316] | worse than intact | 0.403 [0.325, 0.484] |
| prefix(21) | [0, 21) | 0.7094 | -0.0431 [-0.0513, -0.0351] | worse than intact | 0.344 [0.273, 0.421] |
| prefix(24) | [0, 24) | 0.7032 | -0.0493 [-0.0576, -0.0410] | worse than intact | 0.251 [0.189, 0.317] |
| suffix(4) | [4, 28) | 0.6847 | -0.0678 [-0.0786, -0.0570] | worse than intact | -0.030 [-0.201, 0.122] |
| suffix(7) | [7, 28) | 0.6681 | -0.0844 [-0.0949, -0.0743] | worse than intact | -0.283 [-0.469, -0.126] |
| suffix(10) | [10, 28) | 0.6702 | -0.0823 [-0.0923, -0.0726] | worse than intact | -0.251 [-0.423, -0.105] |
| suffix(14) | [14, 28) | 0.6786 | -0.0739 [-0.0836, -0.0640] | worse than intact | -0.123 [-0.292, 0.022] |
| suffix(18) | [18, 28) | 0.6929 | -0.0596 [-0.0691, -0.0503] | worse than intact | 0.093 [-0.061, 0.233] |
| suffix(21) | [21, 28) | 0.7183 | -0.0342 [-0.0427, -0.0258] | worse than intact | 0.480 [0.356, 0.598] |
| suffix(24) | [24, 28) | 0.7273 | -0.0252 [-0.0329, -0.0174] | worse than intact | 0.617 [0.504, 0.727] |
| full cut | all 28 | 0.6867 | -0.0658 [-0.0746, -0.0571] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 2.2, D50 13.0 [10.4, 16.7], D80 24.8 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 18.8, D50 21.4 [20.3, 23.9], D80 25.9 of 28 layers.  (curve is NOT monotone; read with care)

#### POPE AUROC image-only, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7215 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.7326 | +0.0111 [+0.0082, +0.0140] | better than intact | 1.058 [1.041, 1.075] |
| prefix(7) | [0, 7) | 0.7342 | +0.0127 [+0.0094, +0.0162] | better than intact | 1.066 [1.047, 1.087] |
| prefix(10) | [0, 10) | 0.7373 | +0.0157 [+0.0101, +0.0216] | better than intact | 1.082 [1.051, 1.116] |
| prefix(14) | [0, 14) | 0.7524 | +0.0309 [+0.0247, +0.0374] | better than intact | 1.161 [1.124, 1.202] |
| prefix(18) | [0, 18) | 0.7430 | +0.0215 [+0.0134, +0.0299] | better than intact | 1.112 [1.067, 1.163] |
| prefix(21) | [0, 21) | 0.7085 | -0.0130 [-0.0222, -0.0032] | worse than intact | 0.933 [0.890, 0.983] |
| prefix(24) | [0, 24) | 0.6532 | -0.0683 [-0.0803, -0.0564] | worse than intact | 0.645 [0.607, 0.690] |
| suffix(4) | [4, 28) | 0.5571 | -0.1644 [-0.1786, -0.1491] | worse than intact | 0.146 [0.083, 0.208] |
| suffix(7) | [7, 28) | 0.5879 | -0.1337 [-0.1474, -0.1197] | worse than intact | 0.306 [0.252, 0.357] |
| suffix(10) | [10, 28) | 0.5946 | -0.1270 [-0.1410, -0.1123] | worse than intact | 0.341 [0.289, 0.391] |
| suffix(14) | [14, 28) | 0.5813 | -0.1402 [-0.1543, -0.1259] | worse than intact | 0.272 [0.217, 0.327] |
| suffix(18) | [18, 28) | 0.6541 | -0.0674 [-0.0803, -0.0550] | worse than intact | 0.650 [0.593, 0.704] |
| suffix(21) | [21, 28) | 0.7076 | -0.0139 [-0.0239, -0.0037] | worse than intact | 0.928 [0.878, 0.980] |
| suffix(24) | [24, 28) | 0.7151 | -0.0064 [-0.0161, +0.0039] | unresolved | 0.967 [0.917, 1.021] |
| full cut | all 28 | 0.5289 | -0.1926 [-0.2070, -0.1776] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 22.4, D50 24.9 [24.7, 25.1], D80 26.8 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 5.0, D50 16.3 [15.7, 16.8], D80 19.6 of 28 layers.  (curve is NOT monotone; read with care)

#### POPE AUROC gray-referenced, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7321 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.6418 | -0.0903 [-0.1042, -0.0758] | worse than intact | 0.611 [0.557, 0.666] |
| prefix(7) | [0, 7) | 0.6956 | -0.0365 [-0.0485, -0.0250] | worse than intact | 0.843 [0.795, 0.890] |
| prefix(10) | [0, 10) | 0.7535 | +0.0214 [+0.0124, +0.0299] | better than intact | 1.092 [1.052, 1.133] |
| prefix(14) | [0, 14) | 0.7663 | +0.0343 [+0.0248, +0.0435] | better than intact | 1.148 [1.104, 1.192] |
| prefix(18) | [0, 18) | 0.7454 | +0.0134 [+0.0018, +0.0248] | better than intact | 1.058 [1.008, 1.109] |
| prefix(21) | [0, 21) | 0.7153 | -0.0168 [-0.0299, -0.0040] | worse than intact | 0.928 [0.874, 0.983] |
| prefix(24) | [0, 24) | 0.6795 | -0.0526 [-0.0667, -0.0385] | worse than intact | 0.773 [0.719, 0.830] |
| suffix(4) | [4, 28) | 0.4811 | -0.2509 [-0.2681, -0.2335] | worse than intact | -0.081 [-0.129, -0.031] |
| suffix(7) | [7, 28) | 0.5874 | -0.1447 [-0.1629, -0.1265] | worse than intact | 0.376 [0.311, 0.439] |
| suffix(10) | [10, 28) | 0.6290 | -0.1031 [-0.1201, -0.0873] | worse than intact | 0.556 [0.492, 0.616] |
| suffix(14) | [14, 28) | 0.5721 | -0.1599 [-0.1778, -0.1422] | worse than intact | 0.311 [0.239, 0.381] |
| suffix(18) | [18, 28) | 0.6381 | -0.0940 [-0.1100, -0.0777] | worse than intact | 0.595 [0.526, 0.666] |
| suffix(21) | [21, 28) | 0.6904 | -0.0417 [-0.0543, -0.0296] | worse than intact | 0.820 [0.772, 0.870] |
| suffix(24) | [24, 28) | 0.7294 | -0.0027 [-0.0111, +0.0060] | unresolved | 0.988 [0.953, 1.027] |
| full cut | all 28 | 0.5000 | -0.2321 [-0.2454, -0.2187] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 23.5, D50 25.4 [25.2, 25.6], D80 27.0 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 5.7, D50 15.6 [14.3, 17.2], D80 20.7 of 28 layers.  (curve is NOT monotone; read with care)

## P (two-pass, shared weights; cut in its reading pass)

#### COCO-1000 content-token NLL

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 4.3527 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 4.4896 | +0.1369 [+0.1074, +0.1671] | worse than intact | 0.768 [0.729, 0.810] |
| prefix(7) | [0, 7) | 4.4785 | +0.1258 [+0.0958, +0.1562] | worse than intact | 0.787 [0.747, 0.829] |
| prefix(10) | [0, 10) | 4.4581 | +0.1054 [+0.0751, +0.1364] | worse than intact | 0.821 [0.780, 0.865] |
| prefix(14) | [0, 14) | 4.4874 | +0.1347 [+0.1027, +0.1673] | worse than intact | 0.772 [0.731, 0.816] |
| prefix(18) | [0, 18) | 4.5586 | +0.2059 [+0.1723, +0.2396] | worse than intact | 0.651 [0.616, 0.690] |
| prefix(21) | [0, 21) | 4.6387 | +0.2860 [+0.2512, +0.3210] | worse than intact | 0.515 [0.486, 0.547] |
| prefix(24) | [0, 24) | 4.7184 | +0.3657 [+0.3301, +0.4021] | worse than intact | 0.380 [0.358, 0.405] |
| suffix(4) | [4, 28) | 7.1710 | +2.8183 [+2.7387, +2.8980] | worse than intact | -3.778 [-4.047, -3.533] |
| suffix(7) | [7, 28) | 6.7264 | +2.3738 [+2.3036, +2.4449] | worse than intact | -3.024 [-3.250, -2.819] |
| suffix(10) | [10, 28) | 6.2735 | +1.9209 [+1.8558, +1.9871] | worse than intact | -2.256 [-2.430, -2.097] |
| suffix(14) | [14, 28) | 6.5235 | +2.1709 [+2.1055, +2.2360] | worse than intact | -2.680 [-2.887, -2.491] |
| suffix(18) | [18, 28) | 6.2249 | +1.8722 [+1.8112, +1.9342] | worse than intact | -2.174 [-2.376, -1.989] |
| suffix(21) | [21, 28) | 5.7846 | +1.4319 [+1.3844, +1.4793] | worse than intact | -1.428 [-1.598, -1.273] |
| suffix(24) | [24, 28) | 5.4000 | +1.0474 [+1.0088, +1.0862] | worse than intact | -0.776 [-0.913, -0.651] |
| full cut | all 28 | 4.9425 | +0.5899 [+0.5504, +0.6307] | worse than intact | -0.000 [-0.000, 0.000] |

Read depth, prefix curve: D20 3.8, D50 21.3 [20.7, 22.0], D80 25.9 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 26.2, D50 26.9 [26.8, 27.0], D80 27.5 of 28 layers.  (curve is NOT monotone; read with care)

#### SugarCrepe pooled accuracy, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7566 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.7316 | -0.0250 [-0.0321, -0.0180] | worse than intact | 0.606 [0.511, 0.703] |
| prefix(7) | [0, 7) | 0.7309 | -0.0257 [-0.0328, -0.0186] | worse than intact | 0.595 [0.502, 0.691] |
| prefix(10) | [0, 10) | 0.7317 | -0.0249 [-0.0321, -0.0177] | worse than intact | 0.608 [0.517, 0.704] |
| prefix(14) | [0, 14) | 0.7216 | -0.0350 [-0.0427, -0.0276] | worse than intact | 0.449 [0.362, 0.537] |
| prefix(18) | [0, 18) | 0.7151 | -0.0415 [-0.0497, -0.0337] | worse than intact | 0.346 [0.261, 0.429] |
| prefix(21) | [0, 21) | 0.7091 | -0.0475 [-0.0557, -0.0397] | worse than intact | 0.252 [0.176, 0.327] |
| prefix(24) | [0, 24) | 0.7071 | -0.0495 [-0.0579, -0.0415] | worse than intact | 0.220 [0.156, 0.285] |
| suffix(4) | [4, 28) | 0.6702 | -0.0864 [-0.0969, -0.0756] | worse than intact | -0.361 [-0.560, -0.188] |
| suffix(7) | [7, 28) | 0.6621 | -0.0945 [-0.1048, -0.0841] | worse than intact | -0.488 [-0.704, -0.304] |
| suffix(10) | [10, 28) | 0.6549 | -0.1017 [-0.1120, -0.0917] | worse than intact | -0.602 [-0.824, -0.415] |
| suffix(14) | [14, 28) | 0.6759 | -0.0807 [-0.0907, -0.0708] | worse than intact | -0.270 [-0.457, -0.108] |
| suffix(18) | [18, 28) | 0.6910 | -0.0656 [-0.0752, -0.0559] | worse than intact | -0.034 [-0.201, 0.117] |
| suffix(21) | [21, 28) | 0.7200 | -0.0366 [-0.0450, -0.0281] | worse than intact | 0.423 [0.296, 0.549] |
| suffix(24) | [24, 28) | 0.7273 | -0.0293 [-0.0370, -0.0216] | worse than intact | 0.539 [0.414, 0.654] |
| full cut | all 28 | 0.6931 | -0.0635 [-0.0724, -0.0549] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 2.0, D50 12.7 [10.3, 15.2], D80 24.4 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 19.5, D50 23.0 [20.7, 24.6], D80 26.3 of 28 layers.  (curve is NOT monotone; read with care)

#### POPE AUROC image-only, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7214 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.7273 | +0.0060 [+0.0032, +0.0086] | better than intact | 1.030 [1.016, 1.044] |
| prefix(7) | [0, 7) | 0.7300 | +0.0086 [+0.0052, +0.0121] | better than intact | 1.043 [1.025, 1.061] |
| prefix(10) | [0, 10) | 0.7341 | +0.0127 [+0.0073, +0.0182] | better than intact | 1.063 [1.035, 1.093] |
| prefix(14) | [0, 14) | 0.7438 | +0.0224 [+0.0164, +0.0286] | better than intact | 1.111 [1.079, 1.149] |
| prefix(18) | [0, 18) | 0.7294 | +0.0080 [-0.0002, +0.0165] | unresolved | 1.040 [0.999, 1.086] |
| prefix(21) | [0, 21) | 0.6952 | -0.0261 [-0.0359, -0.0164] | worse than intact | 0.870 [0.829, 0.915] |
| prefix(24) | [0, 24) | 0.6398 | -0.0816 [-0.0938, -0.0694] | worse than intact | 0.594 [0.557, 0.635] |
| suffix(4) | [4, 28) | 0.5736 | -0.1477 [-0.1617, -0.1341] | worse than intact | 0.265 [0.205, 0.321] |
| suffix(7) | [7, 28) | 0.5643 | -0.1571 [-0.1708, -0.1436] | worse than intact | 0.218 [0.162, 0.272] |
| suffix(10) | [10, 28) | 0.5933 | -0.1280 [-0.1423, -0.1145] | worse than intact | 0.363 [0.307, 0.416] |
| suffix(14) | [14, 28) | 0.6271 | -0.0943 [-0.1081, -0.0807] | worse than intact | 0.531 [0.473, 0.585] |
| suffix(18) | [18, 28) | 0.6592 | -0.0621 [-0.0746, -0.0501] | worse than intact | 0.691 [0.636, 0.742] |
| suffix(21) | [21, 28) | 0.7075 | -0.0139 [-0.0243, -0.0035] | worse than intact | 0.931 [0.881, 0.982] |
| suffix(24) | [24, 28) | 0.7143 | -0.0070 [-0.0163, +0.0032] | unresolved | 0.965 [0.920, 1.016] |
| full cut | all 28 | 0.5204 | -0.2009 [-0.2151, -0.1870] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 21.8, D50 24.6 [24.4, 24.8], D80 26.7 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 3.3, D50 13.3 [12.0, 14.6], D80 19.4 of 28 layers.  (curve is NOT monotone; read with care)

#### POPE AUROC gray-referenced, period-free

| cut | layers cut | value | vs intact (paired) | verdict | retained |
| --- | --- | ---: | ---: | --- | ---: |
| intact | none | 0.7094 | +0.0000 [+0.0000, +0.0000] | unresolved | 1.000 [1.000, 1.000] |
| prefix(4) | [0, 4) | 0.6253 | -0.0840 [-0.0971, -0.0713] | worse than intact | 0.599 [0.541, 0.657] |
| prefix(7) | [0, 7) | 0.6910 | -0.0184 [-0.0296, -0.0076] | worse than intact | 0.912 [0.860, 0.963] |
| prefix(10) | [0, 10) | 0.7500 | +0.0407 [+0.0308, +0.0501] | better than intact | 1.194 [1.145, 1.245] |
| prefix(14) | [0, 14) | 0.7593 | +0.0499 [+0.0395, +0.0599] | better than intact | 1.238 [1.186, 1.293] |
| prefix(18) | [0, 18) | 0.7347 | +0.0254 [+0.0143, +0.0366] | better than intact | 1.121 [1.067, 1.180] |
| prefix(21) | [0, 21) | 0.7025 | -0.0068 [-0.0188, +0.0053] | unresolved | 0.967 [0.911, 1.025] |
| prefix(24) | [0, 24) | 0.6726 | -0.0368 [-0.0493, -0.0245] | worse than intact | 0.824 [0.768, 0.880] |
| suffix(4) | [4, 28) | 0.5138 | -0.1956 [-0.2119, -0.1794] | worse than intact | 0.066 [0.015, 0.118] |
| suffix(7) | [7, 28) | 0.5040 | -0.2053 [-0.2227, -0.1885] | worse than intact | 0.019 [-0.036, 0.075] |
| suffix(10) | [10, 28) | 0.5368 | -0.1726 [-0.1897, -0.1561] | worse than intact | 0.176 [0.117, 0.235] |
| suffix(14) | [14, 28) | 0.6018 | -0.1075 [-0.1250, -0.0902] | worse than intact | 0.486 [0.414, 0.558] |
| suffix(18) | [18, 28) | 0.5674 | -0.1420 [-0.1584, -0.1260] | worse than intact | 0.322 [0.250, 0.392] |
| suffix(21) | [21, 28) | 0.6409 | -0.0685 [-0.0806, -0.0568] | worse than intact | 0.673 [0.618, 0.726] |
| suffix(24) | [24, 28) | 0.7064 | -0.0030 [-0.0113, +0.0057] | unresolved | 0.986 [0.947, 1.027] |
| full cut | all 28 | 0.5000 | -0.2094 [-0.2213, -0.1973] | worse than intact | 0.000 [0.000, 0.000] |

Read depth, prefix curve: D20 24.1, D50 25.6 [25.4, 25.7], D80 27.0 of 28 layers.  (curve is NOT monotone; read with care)
Read depth, suffix curve: D20 10.4, D50 19.1 [18.4, 19.6], D80 22.2 of 28 layers.  (curve is NOT monotone; read with care)

