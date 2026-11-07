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
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | 44.1497 | 43.5599 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | Scene & Object | 47.6204 | 46.0919 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | People & Activity | 39.3489 | 48.0321 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | Text & Interface | 42.8239 | 36.1262 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | Design & Knowledge | 41.7049 | 36.9386 | 52 |
