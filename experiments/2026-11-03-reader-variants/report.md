# SMA-60 complete six-reader closeout

Separate text/image softmaxes lower COCO caption NLL: difference vs native -0.05219 [-0.07004, -0.03481] nats (paired 95% CI), closing 17.6% of the native-to-separate-tower gap; the text-K/V version gives -0.04784 [-0.06511, -0.03059] (16.1%). Both pass the image-use rule; the other four readers do not qualify. The fixed rule carries the separate-softmax reader.

| Reader                                            | COCO NLL | Difference vs N-dist [paired 95% CI] | Gap closed | CAPEval C % | CAPEval P % |
| ------------------------------------------------- | -------- | ------------------------------------ | ---------- | ----------- | ----------- |
| [R-CE](results/n-reader-s42/tier_a.json)          | 4.85771  | -0.00503 [-0.02106, +0.01109]        | 1.7%       | 44.45       | 42.77       |
| [R-AVR](results/n-reader-avr-s42/tier_a.json)     | 4.86880  | +0.00607 [-0.01005, +0.02248]        | -2.0%      | 44.59       | 43.64       |
| [R-SEP](results/n-reader-sep-s42/tier_a.json)     | 4.81054  | -0.05219 [-0.07004, -0.03481]        | 17.6%      | 43.13       | 44.30       |
| [R-TKV](results/n-reader-text-kv-s42/tier_a.json) | 4.81490  | -0.04784 [-0.06511, -0.03059]        | 16.1%      | 44.15       | 43.60       |
| [R-KVC](results/n-reader-kv-copy-s42/tier_a.json) | 4.88694  | +0.02421 [+0.01101, +0.03736]        | -8.1%      | 42.89       | 43.33       |
| [R-GAIN](results/n-reader-gains-s42/tier_a.json)  | 4.86843  | +0.00570 [-0.00017, +0.01141]        | -1.9%      | 41.42       | 39.50       |

R-SEP minus R-CE is -0.04717 [-0.06072, -0.03391] nats, a counting gain. This contrast keeps the image message and its writer, and removes the native mixed read, supporting separate normalization on this recipe. R-TKV minus R-SEP is +0.00436 [-0.00463, +0.01359]; it does not count, so this experiment provides no counting evidence that text K/V improves that single-pass reader. Neither tests re-encoding the image rows in a second pass. Against N-dist, the shuffled-gap changes are +0.09437 [+0.07202, +0.11671] for R-SEP and +0.07705 [+0.05525, +0.09866] for R-TKV, both positive with intervals excluding zero. Both are secondary levers, and neither reaches the half-gap threshold. R-SEP has the lowest candidate NLL; R-TKV is not worse by a counting amount and has the same added-parameter count, so the specified ordering retains R-SEP. R-KVC is significantly worse than N-dist and is dropped by the rule. R-CE, R-AVR and R-GAIN show no counting gain. The other mechanism contrasts are recorded but not interpreted, because neither member is a candidate under the preregistered gate.

## Paired image-use and caption-quality changes

Every number below is reader minus N-dist. COCO uses 1,000 matched images/token counts; ReCap uses 256; CAPEval uses the same 300 images and checklist totals in all three passes. All intervals are the specified paired 95% intervals, with two-level image/pass resampling for CAPEval. All arms and comparators resolve to Azure `gpt-5.4-2026-03-05`, using the project's CAPEval-style protocol (official prompt/parser/aggregation, GPT replacing the official Qwen judge).

| Reader                                            | COCO shuffled gap             | COCO blank gap                | ReCap shuffled gap            | ReCap text-only gap           | ReCap gray gap                |
| ------------------------------------------------- | ----------------------------- | ----------------------------- | ----------------------------- | ----------------------------- | ----------------------------- |
| [R-CE](results/n-reader-s42/tier_a.json)          | +0.09341 [+0.07145, +0.11552] | -0.63449 [-0.66696, -0.60180] | +0.08440 [+0.07973, +0.08902] | +0.04635 [+0.04264, +0.05013] | +0.27814 [+0.26869, +0.28756] |
| [R-AVR](results/n-reader-avr-s42/tier_a.json)     | +0.13184 [+0.10942, +0.15455] | -0.62436 [-0.65976, -0.58940] | +0.10763 [+0.10205, +0.11331] | +0.05425 [+0.05008, +0.05860] | +0.18419 [+0.17636, +0.19221] |
| [R-SEP](results/n-reader-sep-s42/tier_a.json)     | +0.09437 [+0.07202, +0.11671] | -0.53972 [-0.57189, -0.50759] | +0.08662 [+0.08185, +0.09137] | +0.04415 [+0.04043, +0.04792] | +0.33131 [+0.32099, +0.34157] |
| [R-TKV](results/n-reader-text-kv-s42/tier_a.json) | +0.07705 [+0.05525, +0.09866] | -0.58598 [-0.61838, -0.55427] | +0.08497 [+0.08039, +0.08958] | +0.04089 [+0.03720, +0.04468] | +0.33195 [+0.32163, +0.34238] |
| [R-KVC](results/n-reader-kv-copy-s42/tier_a.json) | +0.05178 [+0.03382, +0.07015] | -0.36976 [-0.39881, -0.34022] | +0.07490 [+0.07102, +0.07882] | +0.04511 [+0.04183, +0.04848] | +0.31414 [+0.30435, +0.32408] |
| [R-GAIN](results/n-reader-gains-s42/tier_a.json)  | -0.00197 [-0.00967, +0.00577] | -0.01221 [-0.02219, -0.00209] | +0.00569 [+0.00476, +0.00661] | +0.00480 [+0.00395, +0.00561] | +0.03774 [+0.03575, +0.03976] |

| Reader                                            | CAPEval C change (pp)   | CAPEval P change (pp)   | Yes-rate change (pp)    | Yes-rate % | At cap / looping (of 300) |
| ------------------------------------------------- | ----------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- |
| [R-CE](results/n-reader-s42/tier_a.json)          | +3.357 [+0.689, +6.009] | +2.209 [-0.689, +5.120] | +2.343 [+1.458, +3.239] | 19.011     | 25 / 34                   |
| [R-AVR](results/n-reader-avr-s42/tier_a.json)     | +3.493 [+0.827, +6.119] | +3.077 [-0.015, +6.124] | +2.778 [+1.768, +3.792] | 19.445     | 29 / 39                   |
| [R-SEP](results/n-reader-sep-s42/tier_a.json)     | +2.040 [-0.411, +4.570] | +3.738 [+0.935, +6.521] | +2.439 [+1.546, +3.341] | 19.107     | 27 / 42                   |
| [R-TKV](results/n-reader-text-kv-s42/tier_a.json) | +3.058 [+0.537, +5.504] | +3.037 [+0.226, +5.850] | +2.582 [+1.645, +3.554] | 19.249     | 26 / 38                   |
| [R-KVC](results/n-reader-kv-copy-s42/tier_a.json) | +1.793 [-0.544, +4.016] | +2.767 [+0.276, +5.364] | +1.913 [+1.042, +2.796] | 18.581     | 26 / 36                   |
| [R-GAIN](results/n-reader-gains-s42/tier_a.json)  | +0.330 [-2.184, +2.858] | -1.063 [-3.755, +1.639] | -0.307 [-1.090, +0.477] | 16.360     | 31 / 41                   |

C is checklist coverage and P is precision over mentioned items; a higher C alone is not uniformly better caption quality. Generated caption repetition and cap hits are retained in the readout, not filtered away. R-CE/AVR improve coverage and R-KVC improves precision without qualifying under the primary NLL rule. Both candidates have lower blank-image gaps despite higher shuffled-image gaps; the fixed image-use rule uses the latter and does not imply uniform improvement across interventions.

| Reader                                            | vs X-dist: NLL difference [95% CI] | vs shared S: NLL difference [95% CI] | Fixed-rule disposition                         |
| ------------------------------------------------- | ---------------------------------- | ------------------------------------ | ---------------------------------------------- |
| [R-CE](results/n-reader-s42/tier_a.json)          | +0.29211 [+0.26234, +0.32138]      | +0.03469 [+0.01753, +0.05208]        | No counting gain on the CE-only recipe.        |
| [R-AVR](results/n-reader-avr-s42/tier_a.json)     | +0.30320 [+0.27217, +0.33357]      | +0.04579 [+0.02791, +0.06399]        | No counting gain on the CE-only recipe.        |
| [R-SEP](results/n-reader-sep-s42/tier_a.json)     | +0.24494 [+0.21605, +0.27276]      | -0.01247 [-0.03172, +0.00681]        | Secondary lever; shuffled image-use gap rises. |
| [R-TKV](results/n-reader-text-kv-s42/tier_a.json) | +0.24930 [+0.22089, +0.27704]      | -0.00812 [-0.02688, +0.01068]        | Secondary lever; shuffled image-use gap rises. |
| [R-KVC](results/n-reader-kv-copy-s42/tier_a.json) | +0.32134 [+0.29153, +0.35034]      | +0.06393 [+0.04831, +0.07987]        | Reader hurts; fixed rule says drop it.         |
| [R-GAIN](results/n-reader-gains-s42/tier_a.json)  | +0.30283 [+0.27276, +0.33243]      | +0.04541 [+0.03054, +0.06006]        | No counting gain on the CE-only recipe.        |

## Prespecified mechanism contrasts

| Contrast                            | NLL difference [95% CI]       | Counts at 0.012 nats | Candidate-gated interpretation allowed |
| ----------------------------------- | ----------------------------- | -------------------- | -------------------------------------- |
| n-reader-avr-minus-n-reader         | +0.01110 [+0.00041, +0.02207] | false                | false                                  |
| n-reader-gains-minus-n-reader       | +0.01072 [-0.00494, +0.02621] | false                | false                                  |
| n-reader-sep-minus-n-reader         | -0.04717 [-0.06072, -0.03391] | true                 | true                                   |
| n-reader-text-kv-minus-n-reader-sep | +0.00436 [-0.00463, +0.01359] | false                | true                                   |
| n-reader-kv-copy-minus-n-reader     | +0.02923 [+0.01592, +0.04266] | true                 | false                                  |

## Diagnostic learning curves

No checkpoint is selected from these curves. All decisions use the final 22,667-step checkpoint.

| Reader                                            | 1,000   | 2,500   | 5,000   | 10,000  | 22,667  |
| ------------------------------------------------- | ------- | ------- | ------- | ------- | ------- |
| [R-CE](results/n-reader-s42/tier_a.json)          | 4.73015 | 4.73666 | 4.74089 | 4.81102 | 4.85771 |
| [R-AVR](results/n-reader-avr-s42/tier_a.json)     | 4.68269 | 4.71410 | 4.72596 | 4.81212 | 4.86880 |
| [R-SEP](results/n-reader-sep-s42/tier_a.json)     | 4.58658 | 4.71210 | 4.68093 | 4.79865 | 4.81054 |
| [R-TKV](results/n-reader-text-kv-s42/tier_a.json) | 4.62972 | 4.72705 | 4.69939 | 4.78341 | 4.81490 |
| [R-KVC](results/n-reader-kv-copy-s42/tier_a.json) | 4.78372 | 4.71927 | 4.73981 | 4.83303 | 4.88694 |
| [R-GAIN](results/n-reader-gains-s42/tier_a.json)  | 4.73358 | 4.73308 | 4.75546 | 4.82725 | 4.86843 |

![Held-out trajectories and final contrasts](figures/heldout-closeout.png)

## Other Tier-A diagnostics

POPE values are all-split gray-referenced AUROC; SugarCrepe is all-item raw accuracy; ImageNet-100 is raw zero-shot top-1. The per-arm `tier_a.json` records all subsets, debiased variants and available intervals. SMA-58 retains likelihood summaries but not per-item rows, so baseline likelihood comparisons are descriptive; paired likelihood intervals are not available. Accepted baselines were not rerun.

| Reader                                            | POPE AUROC | SugarCrepe accuracy % | ImageNet-100 top-1 % | L28 CKA | L28 FOSCTTM unpaired / Procrustes | Centroid last / best % |
| ------------------------------------------------- | ---------- | --------------------- | -------------------- | ------- | --------------------------------- | ---------------------- |
| [R-CE](results/n-reader-s42/tier_a.json)          | 0.70416    | 76.53                 | 24.20                | 0.42696 | 0.52250 / 0.02480                 | 72.34 / 72.34          |
| [R-AVR](results/n-reader-avr-s42/tier_a.json)     | 0.63572    | 76.39                 | 25.70                | 0.40159 | 0.60250 / 0.02710                 | 69.16 / 70.62          |
| [R-SEP](results/n-reader-sep-s42/tier_a.json)     | 0.69702    | 77.93                 | 23.50                | 0.38527 | 0.42700 / 0.02650                 | 70.10 / 71.44          |
| [R-TKV](results/n-reader-text-kv-s42/tier_a.json) | 0.66782    | 77.62                 | 23.40                | 0.33803 | 0.40820 / 0.03080                 | 69.00 / 71.42          |
| [R-KVC](results/n-reader-kv-copy-s42/tier_a.json) | 0.68992    | 76.47                 | 20.10                | 0.38920 | 0.62990 / 0.03080                 | 63.80 / 70.92          |
| [R-GAIN](results/n-reader-gains-s42/tier_a.json)  | 0.67581    | 75.86                 | 16.70                | 0.39786 | 0.52460 / 0.03910                 | 38.00 / 49.02          |

Geometry uses 1,000 final pairs and 256 at milestones. Full 29-layer centroid profiles and diagnostic changes against N-dist, X-dist and shared S are retained in [analysis.json](results/analysis.json); geometry changes are descriptive, not paired image-level significance claims. The centroid best-layer value is descriptive, not a checkpoint-selection criterion.

| Reference     | L28 CKA | L28 FOSCTTM unpaired / Procrustes | Centroid last / best % |
| ------------- | ------- | --------------------------------- | ---------------------- |
| n-dist        | 0.40984 | 0.57320 / 0.03690                 | 38.38 / 51.16          |
| x-dist        | 0.45339 | 0.41050 / 0.02890                 | 59.70 / 68.12          |
| n-selfdistill | 0.40221 | 0.60450 / 0.02740                 | 56.12 / 61.78          |

## Training cost and returned artifacts

| Reader                                            | Added parameters | Mean step seconds | Peak GiB | Training GPU-hours |
| ------------------------------------------------- | ---------------- | ----------------- | -------- | ------------------ |
| [R-CE](results/n-reader-s42/tier_a.json)          | 58.7M            | 1.0383            | 36.29    | 26.22              |
| [R-AVR](results/n-reader-avr-s42/tier_a.json)     | 59.2M            | 1.0684            | 37.13    | 26.98              |
| [R-SEP](results/n-reader-sep-s42/tier_a.json)     | 58.7M            | 0.7334            | 34.35    | 18.53              |
| [R-TKV](results/n-reader-text-kv-s42/tier_a.json) | 58.7M            | 0.8863            | 36.12    | 22.36              |
| [R-KVC](results/n-reader-kv-copy-s42/tier_a.json) | 117.5M           | 0.8337            | 39.06    | 21.09              |
| [R-GAIN](results/n-reader-gains-s42/tier_a.json)  | 448              | 0.6957            | 34.17    | 17.61              |

GPU-hours above are four GPUs times trainer runtime for the accepted full run; they exclude preparation, evaluations and superseded early attempts. All 22,667 numeric metric rows per arm are finite. The four owner-authorized fresh runs passed the step-1 anchors and early post-warmup gradient check; the original training recipe and grad clipping remain unchanged. [Training curves](figures/training-curves.png) preserve those trajectories.

All six arms have the final and 1k/2.5k/5k/10k checkpoints returned without optimizer state. Each [arm result directory](results/) contains a SHA-bound `checkpoints.json` consumable by `checkpoint_return.py fetch`. [Closeout component and delivery audit](setup/evidence/pr96-closeout-20261107/closeout.json).

## Decision submitted for captain review

Captain: confirm the separate-softmax reader as the secondary lever carried by the fixed rule and the proposed SMA-31/SMA-36 disposition. Any stacked run needs a composition check and separate owner approval; no follow-on was launched.

The experiment is at `results`, not scientifically accepted or merged. No arm or seed was added, no completed job was resubmitted, and SMA-61's three stopped arms remain stopped. The one-seed paired intervals measure evaluation-sample and judge-pass uncertainty, not training-seed variation. All original raw measurements and outputs stand.
