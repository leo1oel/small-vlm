# SMA-65 prescribed single-pass diagnostic

| Model | Single caption-token NLL | Single content-token NLL | Trained two-pass caption-token NLL |
| --- | ---: | ---: | ---: |
| P | 10.679439 | 11.096187 | 4.573053 |
| P+R | 11.995008 | 12.358701 | 5.054761 |
| S-own (accepted SMA-59 reference) | 4.808872 | Not recorded | Not part of this single-path diagnostic |

All single-path rows use the same 1,000 COCO keys, donor keys, target-token counts, prompt contract and MATH backend. The historical S-own scorer did not save the final-caption-token/content-token sums, so its content-token NLL is unavailable. Caption-token and content-token values are kept separate.

The original overlap label remains UNPROVEN. These are descriptive diagnostics of a path that P and P+R were not trained to use; the primary two-pass results and the owner's scientific acceptance are unchanged.

[Accepted S-own source](https://github.com/leo1oel/small-vlm/blob/6985122ae4c0049ae80762f3f2a73879fa33d093/experiments/2026-10-31-selfdistill-own-teacher/results/n-selfdistill-own-s42/tier_a.json). No inference, judge or training job was added for this reference.
