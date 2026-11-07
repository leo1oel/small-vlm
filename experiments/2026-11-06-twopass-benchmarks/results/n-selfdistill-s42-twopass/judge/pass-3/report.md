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
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | 43.8089 | 43.9902 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | Scene & Object | 46.4413 | 47.8128 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | People & Activity | 40.8028 | 46.2432 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | Text & Interface | 41.9385 | 36.0 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42-twopass | Design & Knowledge | 41.896 | 36.4964 | 52 |
