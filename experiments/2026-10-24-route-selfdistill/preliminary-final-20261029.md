# Preliminary final-checkpoint numerical scores

All values below are at step 22,667, training seed 42. This is a preliminary numerical report, not scientific closeout. Original frozen model source and checkpoint identities are unchanged.

| Arm           | COCO caption NLL | ReCap shuffled gap | POPE AUROC | SugarCrepe accuracy | Centroid last / best | IN100 zero-shot top-1 | CKA L28 | FOSCTTM L28 raw / aligned |
| ------------- | ---------------: | -----------------: | ---------: | ------------------: | -------------------: | --------------------: | ------: | ------------------------: |
| n-dist        |          4.86274 |            0.25118 |     0.6806 |              0.7561 |      0.3838 / 0.5116 |                0.1670 |  0.4098 |           0.5732 / 0.0369 |
| x-dist        |          4.56560 |            0.30293 |     0.6746 |              0.7904 |      0.5970 / 0.6812 |                0.2090 |  0.4534 |           0.4105 / 0.0289 |
| x-route       |          5.22148 |            0.00000 |     0.5000 |              0.7169 |      0.5546 / 0.5546 |                0.0100 |  0.2788 |           0.4888 / 0.0406 |
| n-selfdistill |          4.82302 |            0.22680 |     0.7115 |              0.7576 |      0.5612 / 0.6178 |                0.1830 |  0.4022 |           0.6045 / 0.0274 |

ReCap image use is shuffled-image minus correct-image NLL (nats/token); larger is more image dependence. POPE uses pooled LLR AUROC; SugarCrepe is pooled accuracy. Centroid uses 5,000 validation images; zero-shot ImageNet-100 uses 1,000. Geometry shows matched-layer CKA at L28 and raw / paired-Procrustes FOSCTTM at L28; the full layer summaries and all ReCap ablations are in the per-arm JSON.

## Paired COCO differences

B minus A, caption tokens excluding EOS; 10,000 paired image-bootstrap draws, seed 20261014, 95% percentile intervals. These intervals capture image sampling, not training-seed variation.

- x-dist minus n-dist: **-0.29714** [-0.32731, -0.26646] nats/token.
- x-route minus x-dist: **+0.65588** [+0.61886, +0.69322] nats/token.
- n-selfdistill minus n-dist: **-0.03972** [-0.05473, -0.02467] nats/token.

Native/tower NLL gap closed by single-pass self-distillation: 0.134 [0.085, 0.183].

Routed keep fractions (held-out COCO): [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]. The final two-pass comparison is still pending.

## Completed CAPEval judging

All four arms have three completed passes, 300 images and 14,965 checklist items per pass, with zero failed images. C is checklist coverage and P is precision, both in percent. Intervals resample images and then one judge pass per image (10,000 draws).

| Arm           |            C, 95% CI |            P, 95% CI |
| ------------- | -------------------: | -------------------: |
| n-dist        | 41.09 [38.65, 43.63] | 40.56 [37.70, 43.48] |
| x-dist        | 44.89 [42.53, 47.30] | 47.47 [44.67, 50.19] |
| x-route       | 34.76 [30.94, 38.68] |    3.35 [2.64, 4.18] |
| n-selfdistill | 40.98 [38.56, 43.46] | 41.33 [38.42, 44.28] |
