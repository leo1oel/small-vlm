# Preliminary final-checkpoint numerical scores

All values below are at step 22,667, training seed 42. This is a preliminary numerical report, not scientific closeout. Original frozen model source and checkpoint identities are unchanged.

| Arm        | COCO caption NLL | ReCap shuffled gap | POPE AUROC | SugarCrepe accuracy | Centroid last / best | IN100 zero-shot top-1 | CKA L28 | FOSCTTM L28 raw / aligned |
| ---------- | ---------------: | -----------------: | ---------: | ------------------: | -------------------: | --------------------: | ------: | ------------------------: |
| n-dist     |          4.86274 |            0.25118 |     0.6806 |              0.7561 |      0.3838 / 0.5116 |                0.1670 |  0.4098 |           0.4204 / 0.0369 |
| x-dist     |          4.57443 |            0.30335 |     0.6894 |              0.7934 |      0.6102 / 0.6850 |                0.2150 |  0.4606 |           0.4446 / 0.0279 |
| n-dist-mix |          4.89846 |            0.24852 |     0.7019 |              0.7588 |      0.3566 / 0.5100 |                0.1590 |  0.3984 |           0.3505 / 0.0386 |
| x-dist-mix |          4.57432 |            0.31392 |     0.5199 |              0.7976 |      0.5608 / 0.6334 |                0.1760 |  0.4591 |           0.5252 / 0.0267 |

ReCap image use is shuffled-image minus correct-image NLL (nats/token); larger is more image dependence. POPE uses pooled LLR AUROC; SugarCrepe is pooled accuracy. Centroid uses 5,000 validation images; zero-shot ImageNet-100 uses 1,000. Geometry shows matched-layer CKA at L28 and raw / paired-Procrustes FOSCTTM at L28; the full layer summaries and all ReCap ablations are in the per-arm JSON.

## Paired COCO differences

B minus A, caption tokens excluding EOS; 10,000 paired image-bootstrap draws, seed 20261014, 95% percentile intervals. These intervals capture image sampling, not training-seed variation.

- x-dist-mix minus x-dist: **-0.00011** [-0.01110, +0.01089] nats/token.
- n-dist-mix minus n-dist: **+0.03572** [+0.02164, +0.04988] nats/token.
- x-dist minus n-dist: **-0.28831** [-0.31799, -0.25768] nats/token.
- x-dist-mix minus n-dist-mix: **-0.32414** [-0.35752, -0.29060] nats/token.

Fraction of the historical 0.0999-nat teacher-fidelity gap closed: 0.001 [-0.109, 0.111]. The historical denominator is fixed; E1.1's largest within-arm seed spread was 0.0059 nats/token. No cross-cluster model comparison is substituted for the matched Merlin arms.

## Completed CAPEval judging

All four arms have three completed passes, 300 images and 14,965 checklist items per pass, with zero failed images. C is checklist coverage and P is precision, both in percent. Intervals resample images and then one judge pass per image (10,000 draws).

| Arm        |            C, 95% CI |            P, 95% CI |
| ---------- | -------------------: | -------------------: |
| n-dist     | 42.50 [39.95, 45.19] | 38.97 [36.12, 41.89] |
| x-dist     | 46.02 [43.54, 48.46] | 47.37 [44.59, 50.20] |
| n-dist-mix | 42.90 [40.35, 45.50] | 40.67 [37.76, 43.69] |
| x-dist-mix | 44.99 [42.82, 47.27] | 49.63 [47.01, 52.26] |
