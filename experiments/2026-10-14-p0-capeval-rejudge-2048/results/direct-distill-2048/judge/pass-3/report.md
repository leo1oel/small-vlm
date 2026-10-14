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
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | 33.017 | 22.5663 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Scene & Object | 34.0105 | 25.8145 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | People & Activity | 36.6625 | 17.069 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Text & Interface | 25.0699 | 24.5353 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Design & Knowledge | 32.4541 | 19.6702 | 52 |
