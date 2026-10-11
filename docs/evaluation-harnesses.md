# Evaluation harnesses

This note holds the evaluation details that used to live in `AGENTS.md`, which now links here.
The launchers themselves are indexed in [devtools/README.md](../devtools/README.md#evaluation).

## Caption evaluation (current)

Current Stage-2 checkpoints are compared on CAPEval and on the held-out COCO-1000 caption set.
`devtools/eval_precision_control.slurm <checkpoint> <out_dir>` runs both for one checkpoint on a MIG slice: it scores COCO-1000 with `paper_heldout_score.py`, then writes CAPEval captions with `eval_capeval_caption.py` under the MATH SDPA backend with greedy decoding and `--max-new-tokens 1024`.
`devtools/eval_capeval_judge.slurm` then scores the captions with the GPT judge, reading `CAPTIONS`, `MODEL_NAME` and `OUTPUT_DIR` from the environment and the judge credentials through `vlm_load_secrets` (Bitwarden, else `.env` in the checkout; [running-experiments.md](running-experiments.md#secrets)).
Both write provenance next to the outputs (checkpoint hashes, the environment freeze, the torch and CUDA versions, and the commit).
The COCO-1000 primary metric (`token_weighted_nll` and its gaps) scores the reference plus its final EOS target, which alone is 18-23% of the NLL because training puts EOS only after long captions (audit 3, section 3.2).
`coco1000.json` therefore also reports `caption_token_weighted_nll`, its gaps and bootstrap interval, and `mean_eos_nll` per condition, computed without that EOS target; which metric the conclusions rest on is a separate research decision.
A single judge pass moves coverage and precision by about one to two points on identical captions, so treat smaller differences between arms as noise unless repeated judge passes agree.

## S2 benchmark harness (lmms-eval)

`devtools/s2_bench_eval.slurm` measures a finished chat checkpoint on VMCBench, POPE, MMVP and MMStar through lmms-eval.
It takes only `CKPT` (and an optional `ARM` label, defaulting to the checkpoint's parent directory), because everything that differs between arms is read from the checkpoint's self-describing `config.json`.
The task list and full sets are pinned; set `LIMIT=8` and redirect `OUT_ROOT`, `CAMPAIGN_JSONL` and the Slurm log paths for a smoke run.

The script still carries Hyak-era settings: the `ckpt-all` partition, the `cse-ckpt` account, an `l40s` GPU, and `/gscratch` / `/mmfs1` paths for logs and the Hugging Face dataset cache.
Adapt the partition, account, GPU request and paths before running it on Tillicum.
It derives `REPO` from `SLURM_SUBMIT_DIR`, so submit it from the checkout root.

lmms-eval is pinned to v0.7.2 and installed editable from a source clone at `/gpfs/scrubbed/jiawei/pkgs/lmms-eval` (`[tool.uv.sources]` in `pyproject.toml`), and the script fails when the installed version differs.
It must be editable because lmms-eval packages only `*.yaml`, `*.yml`, `*.json` and `*.txt` data files, so any wheel build drops the extensionless `_default_template_yaml` files that the MMStar and MMVP tasks include.
Set it up once on the eval machine:

```bash
git clone --branch v0.7.2 https://github.com/EvolvingLMMs-Lab/lmms-eval.git /gpfs/scrubbed/jiawei/pkgs/lmms-eval
uv sync --no-group dev --group eval
```

The `eval` group is opt-in and declared as conflicting with `dev` (lmms-eval pins an older wandb), so the eval environment is installed without the dev group.
A non-frozen `uv sync` re-validates every lock source, including this editable path, and fails wherever the clone is absent; elsewhere, sync from the lock with `uv sync --frozen` or `UV_FROZEN=1`, as CI does.
The adapter `vlm.inference.lmms_eval.SmallVLM` implements only `generate_until`, which all four tasks use.

The inference contract is fixed for every arm.
The conversation template comes from `config.conversation_version` and fails loudly if absent, the template owns the system prompt `"You are a helpful assistant."` and task system messages are dropped, decoding uses the task-pinned greedy `generation_kwargs` (do not pass `--gen_kwargs`), and runs use batch size 1, `sdpa` and bf16.
Training-only features (CapPa, caption dropout, auxiliary objectives, distillation teachers) are inert in `generate()`.
The cross-modal mask modes and the routed experts, LoRAs and learnable queries do change the inference graph; they are recorded, not normalized away.

`devtools/s2_collect.py` appends one row per arm and step to `CAMPAIGN_JSONL` (default `${OUT_ROOT}/campaign.jsonl` in the launcher).
Each row carries the metric columns (`S2_VMC` and its four subcategories, `MMStar`, `POPE`, `MMVP`, and `im5`, the item-pooled VMCBench accuracy over the MMStar, ChartQA, RealWorldQA, VizWiz and DocVQA source categories), a fingerprint, and a `leaks` list.
The fingerprint (conversation version, cross-modal mask mode and window, CapPa fraction, expert and LoRA routing, learnable queries, distillation method, image position, image token index) is the anti-contamination check: two rows are a clean head-to-head only when their fingerprints match.
`leaks` names anything that makes a row not comparable, such as an active eval-time cross-modal mask or an lmms-eval version mismatch.
Pinned offline by `tests/test_s2_collect.py`.

With `HF_HUB_OFFLINE=1` the cached dataset snapshot is the revision pin: MMStar `Lin-Chen/MMStar` at `bc98d668…` (val, 1500 items, metric key `average`), VMCBench `suyc21/VMCBench` at `ac748b6f…` (dev, 1000), POPE `lmms-lab/POPE` at `4db12766…` (test, 9000), and MMVP `lmms-lab-eval/MMVP` at `09a45a5d…` (train, 300).

## Stage-1 representation probes

A per-row distillation cosine (`distill_cos`) can be high while every image maps to the same collapsed constant, so it does not show that Stage-1 features carry per-image information.
Check per-image structure instead: pool each image's features into one normalized descriptor and require that self-similarity clearly exceeds cross-image similarity, that retrieval top-1 is well above chance, and that self-similarity stays high after subtracting the across-image mean.
The probe scripts that implemented these checks for the encoder-ablation campaign are in tag `pre-cleanup-20261010`; the current Stage-1 probes are listed under "Retrieval and probes" in `devtools/README.md`.
