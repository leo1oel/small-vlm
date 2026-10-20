# CAPEval eval report

Scores use a **0–100** (percent) scale. Micro-averaged at the model level.

| Metric | Definition |
|--------|------------|
| C | `100 * (yes + no) / total` |
| P | `100 * yes / (yes + no)` |

Eval model (reference): `Azure OpenAI gpt-5.4-2026-03-05 (CAPEval-style)`

## Summary

| model | C | P | n_images | n_error |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | 42.419 | 35.9168 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Scene & Object | 42.7333 | 39.8604 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | People & Activity | 45.2908 | 31.5422 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Text & Interface | 45.6664 | 30.8163 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Design & Knowledge | 35.4358 | 35.2751 | 52 |
