# SMA-57: final analysis (2026-10-30)

The category-balanced mixed Stage-1 does not improve the tower at the final checkpoint: X-mix minus X is -0.00011 nats/token (95% paired CI [-0.01110, +0.01089]). It worsens the native arm by +0.03572 [+0.02164, +0.04988]. At this budget the approved rule selects retaining ImageNet; image diversity is not supported as the limiting lever in these matched runs.

All original training, evaluation and delivery requirements are complete. All original W&B runs are synced and API-verified; all 30 checkpoints have passed Azure byte/SHA verification. The [owner decision recorded by firstmate](https://github.com/leo1oel/small-vlm/pull/80#issuecomment-6529805332) accepts the conclusions and requests no further runs. Firstmate merge is pending. Delivery and acceptance metadata updated 2026-10-31; the reported measurements are unchanged.

## Final checkpoint results

Seed 42, step 22,667; NLL excludes EOS. Higher ReCap shuffled gap means more dependence on the correct image.

| Arm        | COCO NLL | ReCap shuffled gap | POPE LLR AUROC | SugarCrepe accuracy | IN100 zero-shot top-1 | Centroid LM last / best | CKA L28 | FOSCTTM L28 raw / aligned |
| ---------- | -------: | -----------------: | -------------: | ------------------: | --------------------: | ----------------------: | ------: | ------------------------: |
| n-dist     |  4.86274 |            0.25118 |         0.6806 |              0.7561 |                0.1670 |         0.3838 / 0.5116 |  0.4098 |           0.4204 / 0.0369 |
| x-dist     |  4.57443 |            0.30335 |         0.6894 |              0.7934 |                0.2150 |         0.6102 / 0.6850 |  0.4606 |           0.4446 / 0.0279 |
| n-dist-mix |  4.89846 |            0.24852 |         0.7019 |              0.7588 |                0.1590 |         0.3566 / 0.5100 |  0.3984 |           0.3505 / 0.0386 |
| x-dist-mix |  4.57432 |            0.31392 |         0.5199 |              0.7976 |                0.1760 |         0.5608 / 0.6334 |  0.4591 |           0.5252 / 0.0267 |

## Paired primary contrasts

10,000 paired image-bootstrap draws, seed 20261014, percentile 95% CI, identical 1,000 keys/token counts; differences are B minus A, nats/token.

- x-dist-mix minus x-dist: **-0.00011 [-0.01110, +0.01089]**.
- n-dist-mix minus n-dist: **+0.03572 [+0.02164, +0.04988]**.
- x-dist minus n-dist: **-0.28831 [-0.31799, -0.25768]**.
- x-dist-mix minus n-dist-mix: **-0.32414 [-0.35752, -0.29060]**.

Historical teacher-fidelity gap closed: 0.1% [-10.9%, 11.1%], using the fixed 0.0999-nat E1.1 denominator. Its uncertainty is not included. E1.1's largest within-arm training-seed spread was 0.0059 nats.
The interface contrast (X-mix minus N-mix) minus (X minus N) changes by -0.03583 [-0.05314, -0.01846]; the tower's advantage widens because the native mixture arm worsens.

The mixture effects on CAPEval C and P have intervals spanning zero; they do not establish a caption-quality improvement. X-mix POPE AUROC is 0.5199 versus X 0.6894; this secondary deterioration is retained in the report, without attributing a mechanism.

## CAPEval: three complete judge passes

All arms: 300 images, 14,965 checklist items per pass, zero failed images. C, P and yes-rate are percentages; intervals resample images and then judge passes.

| Arm        | C (95% CI)           | P (95% CI)           | Yes-rate (95% CI)    |
| ---------- | -------------------- | -------------------- | -------------------- |
| n-dist     | 42.50 [39.95, 45.19] | 38.97 [36.12, 41.89] | 16.56 [15.38, 17.74] |
| x-dist     | 46.02 [43.54, 48.46] | 47.37 [44.59, 50.20] | 21.80 [20.42, 23.19] |
| n-dist-mix | 42.90 [40.35, 45.50] | 40.67 [37.76, 43.69] | 17.45 [16.22, 18.72] |
| x-dist-mix | 44.99 [42.82, 47.27] | 49.63 [47.01, 52.26] | 22.33 [20.97, 23.71] |

Paired changes in percentage points:

| B minus A                   | C, 95% CI                     | P, 95% CI                      | Yes-rate, 95% CI              |
| --------------------------- | ----------------------------- | ------------------------------ | ----------------------------- |
| x-dist-mix minus x-dist     | -1.03130 [-3.42352, +1.43807] | +2.25898 [-0.45780, +4.91980]  | +0.52567 [-0.54602, +1.62305] |
| n-dist-mix minus n-dist     | +0.40316 [-2.43333, +3.13822] | +1.69627 [-1.25521, +4.76754]  | +0.88651 [-0.02080, +1.81818] |
| x-dist minus n-dist         | +3.52601 [+0.88144, +6.06866] | +8.39467 [+5.48186, +11.30444] | +5.23889 [+4.21816, +6.26787] |
| x-dist-mix minus n-dist-mix | +2.09155 [-0.50324, +4.68008] | +8.95738 [+5.96445, +11.89751] | +4.87805 [+3.76642, +5.99690] |

## Paired ReCap image-use contrasts

Shuffled-image minus correct-image NLL; B minus A, nats/token, 256 paired examples and 10,000 bootstrap draws. All four original image-use ablations and intervals are retained in the JSON.

| B minus A                   | Change in shuffled gap, 95% CI |
| --------------------------- | ------------------------------ |
| x-dist-mix minus x-dist     | +0.01057 [+0.00793, +0.01318]  |
| n-dist-mix minus n-dist     | -0.00266 [-0.00540, -0.00003]  |
| x-dist minus n-dist         | +0.05217 [+0.04723, +0.05720]  |
| x-dist-mix minus n-dist-mix | +0.06540 [+0.06029, +0.07052]  |

## Learning curves and retention

![COCO learning curves](figures/coco-learning-curves.png)

Earlier prescribed checkpoints score better than the fixed final horizon on COCO. They are diagnostic curves; the primary comparison remains the predeclared final checkpoint, with no post-hoc checkpoint selection.

![Centroid profiles](figures/centroid-layers.png)

Centroid: 5,000 train and 5,000 validation images from 100 classes, chance 0.01. The LM and tower representations are shown separately. This probe is in-distribution for the ImageNet prior, which saw four times more ImageNet; retention changes do not override the primary COCO decision.

| Arm        | LM last | LM best (layer) | Tower projected | Tower T28 | Tower best (layer) |
| ---------- | ------: | --------------- | --------------: | --------: | ------------------ |
| n-dist     |  0.3838 | 0.5116 (L22)    |            None |         — | — (—)              |
| x-dist     |  0.6102 | 0.6850 (L00)    |          0.7242 |    0.7536 | 0.7738 (T25)       |
| n-dist-mix |  0.3566 | 0.5100 (L20)    |            None |         — | — (—)              |
| x-dist-mix |  0.5608 | 0.6334 (L00)    |          0.6604 |    0.6934 | 0.7044 (T25)       |

## Training cost

| Arm        | Train hours | Train GPU-h | Mean / median step seconds | Peak allocated GiB |
| ---------- | ----------: | ----------: | -------------------------: | -----------------: |
| n-dist     |       3.132 |      12.529 |            0.4931 / 0.4615 |             30.260 |
| x-dist     |       4.222 |      16.888 |            0.6663 / 0.6271 |             35.474 |
| n-dist-mix |       3.225 |      12.900 |            0.5085 / 0.4756 |             30.260 |
| x-dist-mix |       4.367 |      17.469 |            0.6892 / 0.6504 |             35.474 |

Stage-2 training totals 59.786 GPU-h. With the separately measured Stage-1 command, the total is 89.849 GPU-h, above the original rough 72–80 GPU-h estimate; no extra arms or steps were run.

GPU-h above are `4 × train_runtime / 3600`, excluding preparation, evaluations, retries and delivery. Step times and memory are the rank-0 trainer logs, not independent whole-node measurements. Training losses differ in objective across arms and should not be compared as a common quality metric.

Stage-1 completed 12,520 steps; the training-command wall time was 7.516 h (30.063 GPU-h, includes training-command startup/checkpoint writes). Its trainer did not log step time or peak memory, so neither is inferred. The exact mixture delivered 3,205,120 images each from ImageNet/CC12M/Places365 and 1,602,560 each from Docmatix/WebSight (12,820,480 total). Stream state records one skipped Docmatix decode failure across all ranks; accepted image counts and fractions still match exactly. This is separate from the exclusion-hash build, whose decode-failure gate passed at zero.

![Training and image use](figures/training-and-image-use.png)

## Evidence and limits

- One training seed (42); image/bootstrap intervals do not include training-seed variation.
- Caption-token NLL excludes EOS; all pairings require exactly the same 1000 image keys and token counts.
- Caption-training membership audit remains UNPROVEN in the approved evaluator; no claim of web/ReCap decontamination. Stage1 exclusion hashes were separately verified.
- R prefill image-pass and KV estimates are analytical from measured keep fractions; no inference-kernel speedup is measured.
- Centroid validation is in-distribution for the ImageNet prior, which saw four times more ImageNet; a drop indicates retention rather than the primary outcome.
- Scientific acceptance is recorded separately in the [owner decision](https://github.com/leo1oel/small-vlm/pull/80#issuecomment-6529805332); it is not inferred from technical delivery gates.

[Complete machine-readable analysis](final-analysis-20261030.json.gz) · [Raw per-arm/milestone outputs](results/) · [Public terminal audit and transfer SHA records](setup/evidence/closeout-20261030/) · [Parallel checkpoint-return package](setup/checkpoint-return-r02-parallel-20261030/README.md).

Azure delivery status: **30/30 checkpoints / 270 files / 94,161,165,479 bytes fully verified**, without optimizer state. [Delivery summary and per-run record links](setup/evidence/delivery-verified-20261031/summary.json) and [aggregate gate](setup/checkpoint-return-r02-parallel-20261030/evidence/delivery-gate.json). All per-run `results/<arm>-s42/checkpoints.json` records are committed and fetch-compatible. Original checkpoints remain on Merlin until captain confirmation.

## W&B delivery

All original training runs passed upload and API name/group readback. [Verification gate](setup/checkpoint-return-r01-20261030/evidence/worker/wandb-gate.json).

- [n-dist-mix-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/9nxd4gi3)
- [n-dist-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/ykuj3n37)
- [s1-arm-e-mix-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/4ut6jbre)
- [x-dist-mix-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/yw4rqcwj)
- [x-dist-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/gpq613c4)
