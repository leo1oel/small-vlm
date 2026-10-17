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
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | 32.5159 | 23.0374 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Scene & Object | 33.8542 | 26.3114 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | People & Activity | 31.89 | 19.4252 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Text & Interface | 28.5182 | 21.5686 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Design & Knowledge | 32.9511 | 19.2575 | 52 |
