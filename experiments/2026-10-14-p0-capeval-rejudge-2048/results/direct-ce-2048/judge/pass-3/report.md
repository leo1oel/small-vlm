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
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | 29.1614 | 22.7314 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | Scene & Object | 31.4391 | 25.2146 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | People & Activity | 30.7838 | 17.9671 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | Text & Interface | 29.0774 | 20.8333 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | Design & Knowledge | 21.1391 | 23.3273 | 52 |
