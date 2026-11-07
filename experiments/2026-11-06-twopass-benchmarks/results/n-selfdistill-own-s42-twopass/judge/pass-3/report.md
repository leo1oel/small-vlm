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
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42-twopass | 44.0829 | 42.6558 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42-twopass | Scene & Object | 46.5123 | 46.0599 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42-twopass | People & Activity | 45.67 | 41.3841 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42-twopass | Text & Interface | 40.1678 | 37.935 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42-twopass | Design & Knowledge | 38.8379 | 37.5 | 52 |
