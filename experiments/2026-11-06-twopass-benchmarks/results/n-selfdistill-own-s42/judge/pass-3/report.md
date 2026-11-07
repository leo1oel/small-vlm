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
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | 42.7397 | 38.055 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Scene & Object | 45.2337 | 40.4837 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | People & Activity | 42.5411 | 36.0327 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Text & Interface | 42.9637 | 32.9718 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Design & Knowledge | 36.0856 | 37.7119 | 52 |
