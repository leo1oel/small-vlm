# Merlin launch adapter a01

Scientific code runs only from the immutable approved checkout named in the config. This directory is operational evidence and a scheduler adapter; it does not change the experiment recipe.

- `approval.json`: approved PR head and firstmate comment.
- `configs/` and `manifests/`: exact worker configuration and native resource request.
- `evidence/submission.json`: the actual submitted job. **The matching config and submit invocation have been consumed; never invoke them again.**
- `worker.py`: worker preflight, source checks, bounded local input staging and the prescribed operation. Child private logs are retained remotely and must not be read or transferred.
- `local-validation.json` and `submit-fixture-validation.json`: local AST/cache-copy tests and one-shot submission failure tests.
- `evidence/deployment.json`: exact transferred bytes and SHA256.

Runtime, model and dataset staging run sequentially behind a worker-local lock. The manifest-addressed model/data cache uses eight total read streams, complete original bytes/SHA256 verification, atomic publishing, and strict file identity for reuse. This does not change a running job or an existing frozen source.

A submitted job is not a passed preflight or completed smoke. Inspect the job's public `worker/start.json`, `worker/phases.jsonl`, `worker/worker-preflight.json` and `worker/completion.json`. Native status is queried only while it is nonterminal. No old job, result or controller from earlier experiments is resumed.
