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
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | 34.2198 | 37.7856 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Scene & Object | 37.8463 | 42.042 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | People & Activity | 31.6688 | 36.7265 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Text & Interface | 30.7083 | 30.956 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Design & Knowledge | 30.4281 | 30.5276 | 52 |
