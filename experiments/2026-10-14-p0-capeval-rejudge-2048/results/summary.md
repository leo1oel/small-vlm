| Arm | Cap | Passes | C mean [two-level CI] | C per pass | C spread | P mean [two-level CI] | P per pass | P spread | Yes-rate | At cap | Looping | COCO-1000 shuffle gap, caption tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control-fp32-2048: fp32 ARM-E control (continued distillation), regenerated at 2048 | 2048 | 3 | 41.12 [38.64, 43.63] | 41.28 / 40.72 / 41.36 | 0.64 | 39.96 [37.19, 42.88] | 39.76 / 40.30 / 39.82 | 0.54 | 16.43 | 34 | 45 | +0.735 [0.70, 0.77] |
| conditional-fp32-2048: fp32 ARM-E conditional reader, regenerated at 2048 | 2048 | 3 | 42.59 [40.25, 44.98] | 42.67 / 42.36 / 42.73 | 0.37 | 45.11 [42.27, 48.02] | 45.01 / 45.42 / 44.89 | 0.52 | 19.21 | 31 | 50 | +0.914 [0.88, 0.95] |
| control-bf16-2048: bf16_legacy ARM-E control, regenerated at 2048 | 2048 | 3 | 28.94 [26.39, 31.61] | 28.29 / 28.87 / 29.65 | 1.36 | 19.11 [16.87, 21.52] | 19.61 / 19.16 / 18.57 | 1.04 | 5.53 | 13 | 21 | +0.130 [0.10, 0.16] |
| conditional-bf16-2048: bf16_legacy ARM-E conditional reader, regenerated at 2048 | 2048 | 3 | 33.52 [31.24, 35.89] | 32.89 / 33.44 / 34.22 | 1.33 | 38.41 [35.44, 41.43] | 38.91 / 38.53 / 37.79 | 1.12 | 12.87 | 25 | 44 | +0.624 [0.58, 0.66] |
| external-arm-e-2048: external ARM-E encoder (tower fp32, LM bf16), regenerated at 2048 | 2048 | 3 | 39.98 [37.48, 42.51] | 40.03 / 41.14 / 38.78 | 2.35 | 43.73 [40.57, 46.83] | 43.51 / 42.67 / 45.00 | 2.33 | 17.47 | 31 | 63 | +0.829 [0.80, 0.86] |
| external-siglip2-2048: external SigLIP2-so400m, regenerated at 2048 | 2048 | 3 | 52.24 [50.09, 54.38] | 52.22 / 51.92 / 52.57 | 0.65 | 67.88 [65.95, 69.82] | 67.90 / 68.08 / 67.65 | 0.43 | 35.46 | 37 | 71 | +1.070 [1.03, 1.11] * |
| direct-ce-2048: fp32 direct native, CE (existing 2048 captions) | 2048 | 3 | 29.76 [27.11, 32.48] | 29.34 / 30.77 / 29.16 | 1.60 | 22.19 [19.84, 24.83] | 22.43 / 21.42 / 22.73 | 1.32 | 6.60 | 17 | 21 | - |
| direct-distill-2048: fp32 direct native, CE + distill (existing 2048 captions) | 2048 | 3 | 32.69 [29.76, 35.70] | 32.54 / 32.52 / 33.02 | 0.50 | 22.89 [20.42, 25.66] | 23.08 / 23.04 / 22.57 | 0.51 | 7.48 | 26 | 28 | - |
| control-fp32-1024: fp32 ARM-E control (existing 1024 captions) | 1024 | 3 | 41.59 [39.00, 44.13] | 43.15 / 40.00 / 41.60 | 3.15 | 39.60 [36.73, 42.48] | 38.11 / 41.13 / 39.58 | 3.02 | 16.45 | 60 | 42 | - |
| conditional-fp32-1024: fp32 ARM-E conditional reader (existing 1024 captions) | 1024 | 3 | 43.28 [40.89, 45.72] | 43.30 / 43.15 / 43.39 | 0.24 | 44.44 [41.73, 47.19] | 44.27 / 44.61 / 44.44 | 0.34 | 19.24 | 55 | 49 | - |

\* all target tokens: the checkpoint's terminal newline has no separable EOS target.

| Comparison | b - a | dC [two-level CI] | dP [two-level CI] | CI excludes zero |
| --- | --- | --- | --- | --- |
| R1: separate W_O reader vs control, fp32 | conditional-fp32-2048 - control-fp32-2048 | +1.47 [-1.02, 3.92] | +5.15 [2.34, 7.96] | P |
| R2: fp32 vs bf16_legacy storage, control | control-fp32-2048 - control-bf16-2048 | +12.18 [9.07, 15.29] | +20.85 [17.57, 24.13] | C, P |
| R3: fp32 vs bf16_legacy storage, conditional reader | conditional-fp32-2048 - conditional-bf16-2048 | +9.07 [6.42, 11.62] | +6.70 [3.49, 9.92] | C, P |
| R4: external ARM-E vs native fp32 control | external-arm-e-2048 - control-fp32-2048 | -1.14 [-3.96, 1.66] | +3.77 [0.84, 6.68] | P |
| R5: external ARM-E vs fp32 conditional reader | external-arm-e-2048 - conditional-fp32-2048 | -2.60 [-5.45, 0.18] | -1.38 [-4.61, 1.75] | neither |
| R6: SigLIP2 vs ARM-E features, both external | external-siglip2-2048 - external-arm-e-2048 | +12.25 [9.55, 14.85] | +24.15 [21.07, 27.24] | C, P |
| R7: direct pair: CE + distill vs CE | direct-distill-2048 - direct-ce-2048 | +2.94 [-0.36, 6.42] | +0.70 [-2.18, 3.58] | neither |
| R8: distilled native vs raw-patch native | control-fp32-2048 - direct-ce-2048 | +11.36 [8.22, 14.53] | +17.77 [14.67, 20.82] | C, P |
| K1: cap 2048 vs 1024, fp32 control | control-fp32-2048 - control-fp32-1024 | -0.47 [-2.44, 1.39] | +0.36 [-1.43, 2.33] | neither |
| K2: cap 2048 vs 1024, fp32 conditional reader | conditional-fp32-2048 - conditional-fp32-1024 | -0.70 [-2.28, 0.89] | +0.67 [-1.01, 2.35] | neither |
