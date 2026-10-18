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
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | 32.8901 | 38.9069 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Scene & Object | 36.5961 | 42.7019 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | People & Activity | 30.4994 | 38.342 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Text & Interface | 28.5648 | 33.1158 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-bf16-2048 | Design & Knowledge | 29.3578 | 31.5104 | 52 |
