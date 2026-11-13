# Arm L readout

## Anchor

K = 1 and the loop-less view of the same weights agree to the last bit over 1000 images (largest absolute caption-NLL difference 0).

## Depth curve

| K   | COCO content NLL | ReCap-256 NLL |
| --- | ---------------- | ------------- |
| 1   | 4.3595           | 1.3657        |
| 2   | 4.3531           | 1.3636        |
| 3   | 4.3540           | 1.3635        |
| 4   | 4.3539           | 1.3635        |
| 5   | 4.3530           | 1.3635        |

## Against P

| Measurement                          | Arm L - P | CI95               | verdict |
| ------------------------------------ | --------- | ------------------ | ------- |
| COCO-1000 content-token NLL          | +0.0013   | [-0.0057, +0.0082] | matches |
| COCO-1000 caption-token NLL          | +0.0030   | [-0.0035, +0.0097] | matches |
| COCO-1000 content-token shuffled gap | +0.0126   | [+0.0026, +0.0225] | better  |
| ReCap-256 NLL                        | -0.0003   | [-0.0013, +0.0007] | matches |
| ReCap-256 shuffled gap               | -0.0003   | [-0.0015, +0.0008] | matches |
| POPE AUROC, image only               | +0.0003   | [-0.0026, +0.0029] | matches |
| SugarCrepe accuracy (pooled)         | -0.0003   | [-0.0040, +0.0036] | matches |
| ImageNet-100 top-1, period-free      | +0.0080   | [-0.0030, +0.0190] | matches |

## Drop criteria

| #   | Test                                    | State  | Detail                                                                    |
| --- | --------------------------------------- | ------ | ------------------------------------------------------------------------- |
| 1   | Arm L better than P on COCO content NLL | fired  | difference +0.0013 nats, CI [-0.005654128149950033, 0.008212831317796418] |
| 2   | K = 4 within 0.05 nats of K = 3         | passed | K = 4 is -0.0001 nats from K = 3                                          |
| 3   | K = 1 within 0.012 nats of P            | passed | K = 1 - P is +0.0068 nats                                                 |
| 4   | image dependence at least P's           | passed | shuffled gap 1.2068 against P's 1.1942                                    |
| 5   | no counted deficit on the benchmark set | passed | no counted deficit                                                        |

Drop criterion 1 fired: the arm's prediction did not hold.
