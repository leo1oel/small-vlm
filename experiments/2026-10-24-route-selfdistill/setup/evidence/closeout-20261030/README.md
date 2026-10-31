# Final evaluation collection (2026-10-30)

Completion-first read-only audit verifies every listed terminal gate, all output bytes and SHA256, approved model head, checkpoint step, inference path and MATH backend. No terminal job was queried natively. Per-unit `all_evaluations_complete: false` is the immutable unit-scope flag; the aggregate audit establishes full planned coverage.

`terminal-audit.json.gz` holds this PR's public original submission/start/completion/gates. `transfer.json` binds each SSH/base64-transfer file's original remote path, complete bytes and SHA to the local collection. All training histories are retained on Merlin and their checkpoint copies are included in Azure return; compact statistics/figures do not replace those originals.

`analyze_closeout.py` generated the final statistical summary using the approved `devtools/eval_stats.py` and the SHA-verified raw files. Inputs include the previously collected final scores and three CAPEval passes. No training-seed uncertainty is inferred from image-level bootstraps.
