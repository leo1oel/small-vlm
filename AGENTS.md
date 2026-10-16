# small-vlm agent guide

small-vlm trains native (encoder-free) vision-language models on Qwen3: raw image patches enter the LM's own decoder layers, Stage-1 distills SigLIP2 features into them, and Stage-2 transplants them into a VLM trained on captions.
This file is the entry point for agents; it stays short and points to the docs that hold the detail.
Put new durable knowledge in the matching `docs/` file, and add a line here only when it is a new place to look or a rule every session needs.

## Where to look

| Need                                                          | Read                                                                                                      |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Layout, how a run flows, config inheritance                   | [docs/architecture.md](docs/architecture.md)                                                              |
| Domain terms (ARM-E, transplant, C/P, read shock)             | [GLOSSARY.md](GLOSSARY.md)                                                                                |
| Running anything on a cluster; per-cluster setup and data     | [docs/running-experiments.md](docs/running-experiments.md), [docs/clusters/](docs/clusters/tillicum.md)   |
| An agent running experiments on a cluster other than Tillicum | [docs/onboarding-external-agent.md](docs/onboarding-external-agent.md)                                    |
| Proposing, running and recording an experiment (Linear + PR)  | [docs/experiment-workflow.md](docs/experiment-workflow.md)                                                |
| Which experiments exist, are running, or finished             | [experiments/README.md](experiments/README.md) and `uv run --no-sync python devtools/experiments.py list` |
| What Phase-0's finished diagnostics changed in the draft      | [docs/phase0-diagnostics-summary.md](docs/phase0-diagnostics-summary.md)                                  |
| Launchers, evaluation scripts, probes                         | [devtools/README.md](devtools/README.md)                                                                  |
| Model and trainer invariants that fail silently               | [docs/model-invariants.md](docs/model-invariants.md)                                                      |
| Energon loading and data sharp edges                          | [docs/data-pipeline.md](docs/data-pipeline.md)                                                            |
| CAPEval, COCO-1000 and the lmms-eval harness                  | [docs/evaluation-harnesses.md](docs/evaluation-harnesses.md)                                              |
| Installing, lint and test commands                            | [docs/installation.md](docs/installation.md), [docs/development.md](docs/development.md)                  |
| Training speed: throughput flags, measurements, benchmarking  | [docs/training-throughput.md](docs/training-throughput.md)                                                |

Files removed in the 2026-10-10 cleanup (older configs, launchers, probes) are in tag `pre-cleanup-20261010`; the list is in the appendix of docs/architecture.md.

## Experiments go through Linear and pull requests

Anything that spends more than a smoke test of GPU time is an experiment with one Linear issue (team SMA, label `experiment`) for discussion and approval and one PR for the code and spec diff, following [docs/experiment-workflow.md](docs/experiment-workflow.md):

1. **Clarify.**
    A captain issue in Todo is a rough instruction (Backlog means do not act yet): `devtools/experiments.py adopt SMA-<n> --title "<precise title>"` keeps the original request verbatim under a Plan section, and you clarify with marked comments (`experiments.py comment`) until the plan is agreed.
1. **Propose.**
    Run `devtools/experiments.py new <slug> --from-linear SMA-<n>` (or `--create-linear` for your own idea), fill the spec, add any config or launcher, and smoke it.
    Push branch `exp/sma-<n>-<id>`, open the PR with `gh pr create --template experiment.md --title "SMA-<n>: <title>"` and labels `experiment` and `exp:proposed`, put its URL in `pr:`, and run `devtools/experiments.py sync`, which moves the issue to Todo and links both.
1. **Wait for approval.**
    The captain approves by moving the issue to Approved (or adding `exp:approved`); never move an issue to Approved, never approve your own proposal, and never launch the full run before that.
    The Linear key acts as the captain's user, so every Linear description and comment you write starts with `🤖 firstmate` (the tooling adds it).
1. **Run the approved commit.**
    Launch only experiments whose runner is you: the issue's `runner:` label, where no label means `tillicum` (docs/experiment-workflow.md#runners).
    `sync` records the approved PR head as `commit:`; launch from a checkout at that commit with `REPO=$PWD sbatch ...`, list the job ids, and run `sync` again.
    After approval only `experiments/<id>/` (and an external runner's own cluster profile) may change; a code change needs a new approval.
1. **Report.**
    When `sync` moves the spec to `results`, evaluate, fill `result:` and the Results section (figures in `experiments/<id>/figures/`, large outputs stay on scratch), run `sync` to post the result to the issue, and ask for review.

## Cluster rules

- The login node has a 16 GB memory cap shared by all of this user's agents; keep login-node Python under about 2 GB and send model loading, GPU work and the full test suite to Slurm (account `video`; `gpu-h200-mig` for small jobs, `gpu-h200` for training).
- The home directory is nearly out of quota; keep caches and scratch under `/gpfs/scrubbed/jiawei/`.
- Never modify the main checkout `/gpfs/projects/krishna/jiaweigu/small-vlm` or the shared venvs (`/gpfs/scrubbed/jiawei/venvs/small-vlm-t214`, `small-vlm-orb`) from a task.
- A worktree's `.venv` links to the shared venv, whose editable `vlm` points at the main checkout: set `PYTHONPATH=$PWD/src:$PWD/devtools`, run with `uv run --no-sync`, and never `uv sync` in a worktree.

## Working on the code

- Every config key is declared with its default in `src/vlm/config/config_schema.py`, and Hydra rejects unknown keys, so a new option starts there.
- New behavior goes behind a flag that defaults off and leaves the default path bit-identical; most features in `modeling_vlm.py` follow this, and their tests check the off path.
    The exception is a training-speed lever that passed the matched-run numerics rule in [docs/training-throughput.md](docs/training-throughput.md): it defaults on, and `trainer.throughput_levers=false` restores the previous bit-identical path for reproducing or resuming older runs.
- Checkpoints are self-describing: inference rebuilds preprocessing from `config.json`, so never rename a model config field without a load-time shim, and refresh any field that records how a run trained on both the fresh-build and reload paths (docs/model-invariants.md).
- After any change to `src/vlm/models/modeling_vlm.py`, regenerate the Hub template with `PYTHONPATH=$PWD/src uv run --no-sync python -m vlm.utils.export_template` and commit `templates/modeling_vlm.py.j2`; `tests/test_inference.py` fails when it is stale.
- Changes to the trainable-parameter setup must keep three things aligned: `set_trainable.py` force-trains visual experts, queries and distill heads regardless of unfreeze flags, the logging groups, and `configure_optimizers`, which silently drops any group it has no mapping for.
- The multimodal splice requires each sample's media sentinel count to equal its queued features, or features leak into the next sample; data and inference paths must keep that contract (docs/model-invariants.md).
- Run tests with `PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python -m pytest -p no:cacheprovider <tests>`, and the lint gate with `uv run --no-sync python devtools/lint.py` (it rewrites files with codespell and ruff before basedpyright).

## Pull requests and commits

- Write PR bodies with the `pr` skill (`.agents/skills/pr`); the default template in `.github/pull_request_template.md` is its format, and experiment PRs use `.github/PULL_REQUEST_TEMPLATE/experiment.md`.
- Use the vocabulary in GLOSSARY.md in specs and PRs.
- Use conventional commit subjects (`feat:`, `fix:`, `docs:`, `chore:`, `test:`), as the history does.
- The `retro` and `codebase-design` skills are installed for retrospectives and module-design work; docs/architecture.md lists the open deepening candidates.
