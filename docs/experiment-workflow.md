# Experiment workflow

Every training or evaluation campaign that spends GPU time goes through a pull request.
The PR carries a written spec of the experiment and any code or config it needs, the captain approves the run on the PR, the agent runs exactly the approved commit, and the results land in the same PR before it merges.
Everything is files in the repository plus Slurm and GitHub labels; there is no extra service.

For how to set up, launch, monitor and evaluate a run on the cluster, read [running-experiments.md](running-experiments.md).
The registry of every experiment and its state is [experiments/README.md](../experiments/README.md).

## Lifecycle

```mermaid
stateDiagram-v2
    [*] --> proposed: agent opens PR with spec + smoke evidence
    proposed --> proposed: captain comments, agent revises
    proposed --> approved: captain adds exp:approved
    approved --> running: jobs submitted (sync)
    running --> results: every listed job COMPLETED (sync)
    results --> done: results reviewed, PR merged
    proposed --> abandoned: PR closed
    running --> abandoned: run stopped, no result worth keeping
    done --> [*]
    abandoned --> [*]
```

The `status:` field in the spec and the `exp:*` label on the PR always say the same thing.

| Status      | Who moves it there             | PR label       | What is true                                                                          |
| ----------- | ------------------------------ | -------------- | ------------------------------------------------------------------------------------- |
| `proposed`  | agent                          | `exp:proposed` | Spec, config and launcher are on the branch with smoke evidence; nothing big has run. |
| `approved`  | captain                        | `exp:approved` | The captain approved running the PR head; the agent records that SHA as `commit`.     |
| `running`   | `devtools/experiments.py sync` | `exp:running`  | The jobs in `jobs:` are submitted.                                                    |
| `results`   | `devtools/experiments.py sync` | `exp:results`  | Every listed job completed; the agent evaluates, writes Results, and asks for review. |
| `done`      | agent, after merge             | none (merged)  | The record is on `main`.                                                              |
| `abandoned` | agent or captain               | none (closed)  | Stopped; the Log says why.                                                            |

Approval is the captain adding the `exp:approved` label or commenting "approved" on the PR.
Because the PRs are opened from the captain's own GitHub account, GitHub's Approve button is not available, so an agent never applies `exp:approved` itself and never treats its own messages as approval.

## Branches, commits and what may change

1. **Branch.**
    Name the branch `exp/<id>`, where `<id>` is `YYYY-MM-DD-slug`, the same as the experiment directory.
    `devtools/experiments.py list` reads specs from unmerged `exp/*` branches, which is how an experiment that only exists on an open PR still shows up in the registry.
1. **Before approval.**
    Commit freely: the spec, configs, launchers, small code changes and their tests.
    Run CPU tests and a short smoke job (for example `smoke` mode of a launcher, a few optimizer steps on one node or MIG slice) so the PR carries evidence that the launch works; larger runs wait for approval.
1. **At approval.**
    Record the approved PR head as `commit:` (full SHA) in the spec, in a commit that touches only `experiments/<id>/`.
    The jobs run that commit from a checkout that stays at it until the last job, including resumes, has started (see [running-experiments.md](running-experiments.md)).
1. **After approval.**
    Commits on the branch may only touch `experiments/<id>/`.
    Check with `git diff --name-only <commit> HEAD -- . ':!experiments'`, which must print nothing.
    A code or config change after approval sends the experiment back to `proposed` and needs a new approval.
1. **Merging.**
    Merge experiment PRs with a merge commit, not squash or rebase, so the recorded `commit` stays in `main`'s history.
    If the code should not land on `main`, ask the captain; the alternative is a records-only PR that adds just `experiments/<id>/`, since GitHub keeps the closed PR's commits reachable at `refs/pull/<n>/head`.

## The spec

Start one with `uv run --no-sync python devtools/experiments.py new <slug>`, which copies [experiments/TEMPLATE.md](../experiments/TEMPLATE.md) to `experiments/<today>-<slug>/README.md`.
The YAML front matter is the machine-readable part and the Markdown body is the record a human reviews.

- `question` is one sentence the result can answer yes or no; the registry table shows it.
- `commit`, `config`, `launcher`, `output_root` and `gpu_budget` say exactly what runs, where it writes, and what it costs.
- `jobs` lists the Slurm jobs whose completion finishes the run, as `{id: <jobid>, arm: <name>, kind: train|eval|judge}`; add evaluation jobs as soon as they are submitted, and when a job fails and is resubmitted, replace it and note the failed id in the Log.
- `result` is the one-line answer, filled at the `results` stage and shown in the registry.

The body sections are Question and hypothesis, Design (one row per arm with exactly what differs), Run (environment and exact commands), Expected outputs, Evaluation plan (metrics, checkpoints, and the decision rule including known noise), Results, and a dated Log.

## Results and figures

Results go in the spec's Results section: lead with the answer to the question, then one table, then caveats.
Small figures (PNG or SVG, under about 1 MB each) go in `experiments/<id>/figures/` and small result tables (CSV or JSON, under about 100 KB) in `experiments/<id>/results/`, both committed and linked from the Results section.
Checkpoints, logs, captions and judge outputs stay under `output_root` on scratch and are referenced by absolute path; never commit them.
A longer analysis can live in `experiments/<id>/report.md`, linked from the spec.

## The PR

Open the PR with the experiment template, `gh pr create --template experiment.md`, which follows the repository's `pr` skill (Summary, Evidence, Merge Danger) and adds the review checklist.
Labels: `experiment` on every experiment PR plus the current `exp:<status>` label; `devtools/experiment_labels.sh` creates them once per repository.
Code PRs that are not experiments use the default template, which is the `pr` skill's.

At each stage change, update the spec, push, swap the label, and leave a one-line PR comment saying what changed (for example "running: jobs 354021-354023 submitted at 9ed8028").
At the `results` stage the comment asks the captain to review the Results section.

## Registry

[experiments/README.md](../experiments/README.md) holds a table of every experiment on the branch it is read from, generated from the specs between the `registry:start` and `registry:end` markers.

- `uv run --no-sync python devtools/experiments.py list` prints every experiment including unmerged `exp/*` branches (run `git fetch origin` first), with live Slurm job states from `sacct`.
- `uv run --no-sync python devtools/experiments.py sync` applies the two Slurm-driven transitions to the specs in your worktree and re-renders the table; commit the result.
- `uv run --no-sync python devtools/experiments.py render` re-renders the table after a hand edit.
- `uv run --no-sync python devtools/experiments.py check` validates every spec and that the table is current; `tests/test_experiments_registry.py` runs it in CI.

On GitHub, `gh pr list --label exp:running` shows the same running set from the PR side.
