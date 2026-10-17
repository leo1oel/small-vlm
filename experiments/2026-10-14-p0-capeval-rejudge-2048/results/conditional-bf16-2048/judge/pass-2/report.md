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
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | 33.438 | 38.5292 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Scene & Object | 36.8234 | 42.9398 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | People & Activity | 32.4273 | 36.5497 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Text & Interface | 30.1957 | 30.7099 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Design & Knowledge | 28.211 | 32.6558 | 52 |
