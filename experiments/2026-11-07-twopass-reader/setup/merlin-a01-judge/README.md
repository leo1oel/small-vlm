# SMA-65 prescribed smoke judges

Two fresh CPU-only jobs, one per completed GPU smoke, run the approved
`eval_capeval_judge.slurm` with LIMIT=20 and PASSES=1, then `eval_stats.py summarize`.
Every input caption and GPU completion receipt is bound by SHA. Runtime and official
CAPEval inputs use the existing verified, locked local-cache protocol. Secrets are
resolved by the approved launcher in process; no credential or private log is read.

These jobs provide the remaining smoke gates, not scientific acceptance. A formal
release still requires both original four-step smokes, P's historical anchor, P+R's
anchor against this launch's P, all two-pass scores/decoding, and both judge completions.
Submission is one-shot; an uncertain result must be reconciled before any further action.
