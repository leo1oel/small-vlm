# SMA-58: final analysis (2026-10-30)

Routing fails the approved quality/cost gate: R minus X is +0.65588 nats/token [0.61886, 0.69322], and all 28 held-out keep fractions are zero from step 2,500 onward. Self-distillation gives a counting single-pass gain of 0.03972 nats [0.02467, 0.05473], closing 13.4% [8.5%, 18.3%] of the N-X gap, below half. Its two-pass path is 4.65668 nats, worse than X by +0.09108 [0.07704, 0.10555]; the prespecified decision therefore selects the shared-weight teacher-quality branch. No follow-on run is launched.

All original training, evaluation and delivery requirements are complete. All original W&B runs are synced and API-verified; all 20 checkpoints have passed Azure byte/SHA verification. The [owner decision recorded by firstmate](https://github.com/leo1oel/small-vlm/pull/82#issuecomment-6529805993) accepts the conclusions and requests no further runs. Firstmate merge is pending. Delivery and acceptance metadata updated 2026-10-31; the reported measurements are unchanged.

## Final checkpoint results

Seed 42, step 22,667; NLL excludes EOS. Higher ReCap shuffled gap means more dependence on the correct image.

| Arm           | COCO NLL | ReCap shuffled gap | POPE LLR AUROC | SugarCrepe accuracy | IN100 zero-shot top-1 | Centroid LM last / best | CKA L28 | FOSCTTM L28 raw / aligned |
| ------------- | -------: | -----------------: | -------------: | ------------------: | --------------------: | ----------------------: | ------: | ------------------------: |
| n-dist        |  4.86274 |            0.25118 |         0.6806 |              0.7561 |                0.1670 |         0.3838 / 0.5116 |  0.4098 |           0.5732 / 0.0369 |
| x-dist        |  4.56560 |            0.30293 |         0.6746 |              0.7904 |                0.2090 |         0.5970 / 0.6812 |  0.4534 |           0.4105 / 0.0289 |
| x-route       |  5.22148 |            0.00000 |         0.5000 |              0.7169 |                0.0100 |         0.5546 / 0.5546 |  0.2788 |           0.4888 / 0.0406 |
| n-selfdistill |  4.82302 |            0.22680 |         0.7115 |              0.7576 |                0.1830 |         0.5612 / 0.6178 |  0.4022 |           0.6045 / 0.0274 |

## Paired primary contrasts

10,000 paired image-bootstrap draws, seed 20261014, percentile 95% CI, identical 1,000 keys/token counts; differences are B minus A, nats/token.

- x-dist minus n-dist: **-0.29714 [-0.32731, -0.26646]**.
- x-route minus x-dist: **+0.65588 [+0.61886, +0.69322]**.
- n-selfdistill minus n-dist: **-0.03972 [-0.05473, -0.02467]**.

## Self-distillation and routing

|  Step | S single NLL | S two-pass NLL | Two-pass minus single, 95% CI | Two-pass minus X, 95% CI      | R mean keep | Analytical R image passes |
| ----: | -----------: | -------------: | ----------------------------- | ----------------------------- | ----------: | ------------------------: |
|  1000 |      4.84914 |        4.74041 | -0.10873 [-0.13404, -0.08378] | +0.21462 [+0.19652, +0.23240] |      0.7939 |                    1.7939 |
|  2500 |      4.68430 |        4.51275 | -0.17155 [-0.19534, -0.14782] | +0.08391 [+0.06847, +0.09915] |      0.0000 |                    1.0000 |
|  5000 |      4.76943 |        4.51919 | -0.25024 [-0.27599, -0.22467] | +0.07408 [+0.06104, +0.08721] |      0.0000 |                    1.0000 |
| 10000 |      4.81069 |        4.58604 | -0.22464 [-0.25151, -0.19764] | +0.09282 [+0.07893, +0.10691] |      0.0000 |                    1.0000 |
| 22667 |      4.82302 |        4.65668 | -0.16634 [-0.19202, -0.14023] | +0.09108 [+0.07704, +0.10555] |      0.0000 |                    1.0000 |

The S gain exceeds the 0.012-nat threshold and its paired interval excludes zero, but closes less than half of the gap. The final two-pass deficit also remains above 0.03 throughout its paired interval. This supports the spec’s shared-weight teacher-quality diagnosis; changing norms/connectors is a proposed captain decision, not an approved new run.

At step 1,000 R keeps 79.39% on average; layers 21, 23–27 are already mostly removed. All 28 layers are zero at 2,500 and later. The final ReCap shuffled gap is zero, POPE AUROC is 0.5 and zero-shot top-1 is chance (0.01), consistent with lost image use. Measured keep fractions imply image-KV fractions of 0.7939 then 0, and analytical prefill of 1.7939 then 1 image passes. N and S single-pass are 1, X is 2; these are not measured kernel speedups.

## CAPEval: three complete judge passes

All arms: 300 images, 14,965 checklist items per pass, zero failed images. C, P and yes-rate are percentages; intervals resample images and then judge passes.

| Arm           | C (95% CI)           | P (95% CI)           | Yes-rate (95% CI)    |
| ------------- | -------------------- | -------------------- | -------------------- |
| n-dist        | 41.09 [38.65, 43.63] | 40.56 [37.70, 43.48] | 16.67 [15.50, 17.83] |
| x-dist        | 44.89 [42.53, 47.30] | 47.47 [44.67, 50.19] | 21.31 [19.94, 22.70] |
| x-route       | 34.76 [30.94, 38.68] | 3.35 [2.64, 4.18]    | 1.16 [0.93, 1.43]    |
| n-selfdistill | 40.98 [38.56, 43.46] | 41.33 [38.42, 44.28] | 16.93 [15.74, 18.15] |

Paired changes in percentage points:

| B minus A                  | C, 95% CI                       | P, 95% CI                        | Yes-rate, 95% CI                 |
| -------------------------- | ------------------------------- | -------------------------------- | -------------------------------- |
| x-dist minus n-dist        | +3.79998 [+1.37826, +6.17508]   | +6.91265 [+4.18068, +9.63550]    | +4.64417 [+3.67123, +5.60675]    |
| x-route minus x-dist       | -10.13476 [-14.12564, -6.09272] | -44.12016 [-46.93935, -41.27694] | -20.14701 [-21.52143, -18.80517] |
| n-selfdistill minus n-dist | -0.10914 [-2.69408, +2.39122]   | +0.76475 [-1.98947, +3.51117]    | +0.26506 [-0.57193, +1.08782]    |

## Paired ReCap image-use contrasts

Shuffled-image minus correct-image NLL; B minus A, nats/token, 256 paired examples and 10,000 bootstrap draws. All four original image-use ablations and intervals are retained in the JSON.

| B minus A                  | Change in shuffled gap, 95% CI |
| -------------------------- | ------------------------------ |
| x-dist minus n-dist        | +0.05174 [+0.04676, +0.05686]  |
| x-route minus x-dist       | -0.30293 [-0.31659, -0.28990]  |
| n-selfdistill minus n-dist | -0.02438 [-0.02669, -0.02214]  |

## Learning curves and retention

![COCO learning curves](figures/coco-learning-curves.png)

Earlier prescribed checkpoints score better than the fixed final horizon on COCO. They are diagnostic curves; the primary comparison remains the predeclared final checkpoint, with no post-hoc checkpoint selection.

![Centroid profiles](figures/centroid-layers.png)

Centroid: 5,000 train and 5,000 validation images from 100 classes, chance 0.01. The LM and tower representations are shown separately. This probe is in-distribution for the ImageNet prior, which saw four times more ImageNet; retention changes do not override the primary COCO decision.

| Arm           | LM last | LM best (layer) | Tower projected | Tower T28 | Tower best (layer) |
| ------------- | ------: | --------------- | --------------: | --------: | ------------------ |
| n-dist        |  0.3838 | 0.5116 (L22)    |            None |         — | — (—)              |
| x-dist        |  0.5970 | 0.6812 (L00)    |          0.7238 |    0.7534 | 0.7736 (T25)       |
| x-route       |  0.5546 | 0.5546 (L00)    |          0.5968 |    0.6168 | 0.6548 (T25)       |
| n-selfdistill |  0.5612 | 0.6178 (L23)    |            None |         — | — (—)              |

## Training cost

| Arm           | Train hours | Train GPU-h | Mean / median step seconds | Peak allocated GiB |
| ------------- | ----------: | ----------: | -------------------------: | -----------------: |
| n-dist        |       3.209 |      12.835 |            0.5052 / 0.4705 |             30.260 |
| x-dist        |       4.259 |      17.035 |            0.6725 / 0.6309 |             35.474 |
| x-route       |       6.322 |      25.288 |            0.9999 / 0.9386 |             36.775 |
| n-selfdistill |       6.608 |      26.431 |            1.0464 / 0.9970 |             41.401 |

Stage-2 training totals 81.589 GPU-h. The original training estimate was about 87 GPU-h.

GPU-h above are `4 × train_runtime / 3600`, excluding preparation, evaluations, retries and delivery. Step times and memory are the rank-0 trainer logs, not independent whole-node measurements. Training losses differ in objective across arms and should not be compared as a common quality metric.

![Training and image use](figures/training-and-image-use.png)

## Evidence and limits

- One training seed (42); image/bootstrap intervals do not include training-seed variation.
- Caption-token NLL excludes EOS; all pairings require exactly the same 1000 image keys and token counts.
- Caption-training membership audit remains UNPROVEN in the approved evaluator; no claim of web/ReCap decontamination. Stage1 exclusion hashes were separately verified.
- R prefill image-pass and KV estimates are analytical from measured keep fractions; no inference-kernel speedup is measured.
- Centroid validation is in-distribution for the ImageNet prior, which saw four times more ImageNet; a drop indicates retention rather than the primary outcome.
- Scientific acceptance is recorded separately in the [owner decision](https://github.com/leo1oel/small-vlm/pull/82#issuecomment-6529805993); it is not inferred from technical delivery gates.

[Complete machine-readable analysis](final-analysis-20261030.json.gz) · [Raw per-arm/milestone outputs](results/) · [Public terminal audit and transfer SHA records](setup/evidence/closeout-20261030/) · [Parallel checkpoint-return package](setup/checkpoint-return-r02-parallel-20261030/README.md).

Azure delivery status: **20/20 checkpoints / 190 files / 69,397,081,706 bytes fully verified**, without optimizer state. [Delivery summary and per-run record links](setup/evidence/delivery-verified-20261031/summary.json) and [aggregate gate](setup/checkpoint-return-r02-parallel-20261030/evidence/delivery-gate.json). All per-run `results/<arm>-s42/checkpoints.json` records are committed and fetch-compatible. Original checkpoints remain on Merlin until captain confirmation.

## W&B delivery

All original training runs passed upload and API name/group readback. [Verification gate](setup/checkpoint-return-r01-20261030/evidence/worker/wandb-gate.json).

- [n-dist-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/9xpqa5mz)
- [n-selfdistill-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/0vodrwf6)
- [x-dist-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/89kke5ym)
- [x-route-s42](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/x25996tz)
