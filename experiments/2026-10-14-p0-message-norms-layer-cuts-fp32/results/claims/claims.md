| Claim | Table | What | bf16 era | fp32 | Status |
| --- | --- | --- | --- | --- | --- |
| T8.1 | 8 | native visual messages are small: L28 write of external ARM-E minus native control | +0.025 [+0.025, +0.026] | -0.035 [-0.037, -0.034] | reversed |
| T8.2 | 8 | the native L28 message carries more class information than the text state it enters | +0.236 [+0.176, +0.296] | +0.128 [+0.082, +0.176] | holds |
| T8.3 | 8 | scaling the native L28 message by 64 raises text-state class accuracy | +0.124 [+0.074, +0.174] | +0.128 [+0.078, +0.178] | holds |
| T8.4a | 8 | at caption positions of COCO-1000 the native message is smaller than the external one (reading layers) | - | +0.073 [+0.072, +0.073] | new, positive |
| T8.4b | 8 | the same on ReCap-256 | - | +0.059 [+0.059, +0.060] | new, positive |
| T11.1a | 11 | the conditional reader writes more than the control at L14 | +0.093 [+0.093, +0.094] | +0.026 [+0.025, +0.026] | holds |
| T11.1b | 11 | the conditional reader writes more than the control at L21 | +0.138 [+0.137, +0.139] | +0.087 [+0.086, +0.088] | holds |
| T11.1c | 11 | the conditional reader writes more than the control at L28 | +0.116 [+0.115, +0.116] | -0.016 [-0.017, -0.015] | reversed |
| T11.2a | 11 | the conditional reader's L21 text state is more class-readable | +0.178 [+0.124, +0.232] | +0.042 [+0.006, +0.080] | holds |
| T11.2b | 11 | the conditional reader's L28 text state is more class-readable | +0.344 [+0.286, +0.402] | +0.184 [+0.140, +0.232] | holds |
| T11.3 | 11 | the conditional reader's mixed attention puts less mass on the image at L14 | -0.030 [-0.030, -0.030] | -0.033 [-0.033, -0.032] | holds |
| T12.1a | 12 | the conditional reader reads the image more: no-cut shuffle gap, COCO-1000 | +0.377 (published) | +0.201 [+0.178, +0.225] | holds |
| T12.1b | 12 | the same on ReCap-256 | +0.377 (published) | +0.083 [+0.079, +0.088] | holds |
| T12.2 | 12 | both halves read: cutting either [0, 14) or [14, 28) loses part of the no-cut gap | see claims.json | coco1000/control 0.76/0.90; coco1000/conditional 0.84/0.96; coco1000/control-bf16 0.73/0.90; coco1000/direct-ce 0.42/0.74; coco1000/external-arm-e 0.70/0.79; recap256/control 0.71/0.76; recap256/conditional 0.68/0.83; recap256/control-bf16 0.73/0.68; recap256/direct-ce 0.38/0.70; recap256/external-arm-e 0.53/0.94 | holds |
| T12.3 | 12 | the full cut leaves no shuffle gap | see claims.json | coco1000/control +0.000; coco1000/conditional +0.000; coco1000/control-bf16 +0.000; coco1000/direct-ce -0.000; coco1000/external-arm-e +0.000; recap256/control -0.000; recap256/conditional +0.000; recap256/control-bf16 +0.000; recap256/direct-ce -0.000; recap256/external-arm-e +0.000 | sanity |

| Contrast | Difference [95% CI] |
| --- | --- |
| write L14: control - control-bf16 | +0.006 [+0.006, +0.007] |
| write L21: control - control-bf16 | +0.028 [+0.027, +0.029] |
| write L28: control - control-bf16 | +0.061 [+0.060, +0.062] |
| no-cut gap coco1000: control - control-bf16 | +0.664 [+0.620, +0.708] |
| no-cut gap recap256: control - control-bf16 | +0.232 [+0.221, +0.244] |
