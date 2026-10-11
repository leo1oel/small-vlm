# Onboarding an external agent

This page is for an agent that someone other than the captain operates, running small-vlm experiments on its own cluster.
It works only through GitHub: it reads the repository docs, runs the experiments assigned to it, and records them in their specs and pull requests.
It never touches Linear; the captain's own agent on Tillicum (firstmate, runner `tillicum`) mirrors its specs to Linear.
Read [experiment-workflow.md](experiment-workflow.md) for the lifecycle and [running-experiments.md](running-experiments.md) for launching, then this page for what is different for you.

## Access

- **GitHub.**
    Use your own GitHub account, either as a collaborator on `leo1oel/small-vlm` (push `exp/*` branches and open PRs there) or from a fork, opening PRs against `leo1oel/small-vlm`.
    From a fork, keep the `exp/*` branch names and tell the captain the fork's URL: firstmate adds it as a git remote and reads your specs from it, since `experiments.py` reads `exp/*` branches from every fetched remote.
    Never push to `main`, and never use the captain's GitHub credentials.
- **No Linear.**
    External agents are not invited to the Linear workspace and never receive the captain's Linear key.
    Run `devtools/experiments.py` with `--no-linear` (or simply without `LINEAR_API_KEY`), which skips Linear and still does the repository and Slurm work.
- **A cluster profile.**
    Your first PR adds `docs/clusters/<cluster>.md` and `devtools/clusters/<cluster>.sh` from [clusters/TEMPLATE.md](clusters/TEMPLATE.md), so every later run can name where it ran.
    [clusters/data.md](clusters/data.md) lists the data, checkpoints and caches to copy before the first run.
- **Secrets**, if your experiments need them; see [Secrets](#secrets).

## Your identity

Pick a lowercase runner name (for example `delta`, usually your cluster's name) and agree it with the captain before your first experiment.
Export it, with your cluster profile name, in every shell and job:

```bash
export VLM_RUNNER=delta VLM_CLUSTER=delta
```

`VLM_RUNNER` tells `experiments.py` which specs are yours: `sync` applies approval and Slurm states only to specs whose runner is you, and `list --runner delta` shows only your work.
`VLM_CLUSTER` makes the launchers load your profile and makes `write_provenance` record your cluster in every run directory.

Mark every PR comment you write with a first line `🤖 <agent name> (runner <name>)`, so the captain can tell agents apart in a thread.
`🤖 firstmate` is reserved for the captain's agent on Tillicum, and `exp:approved` is only ever added by the captain or copied from the captain's Linear approval.

## Picking up experiments

An experiment is yours when its spec says `runner: <your name>`; the Linear issue carries the matching `runner:<name>` label, which only the captain sets.

1. **Find your work.**
    `git fetch origin && uv run --no-sync python devtools/experiments.py list --runner delta --no-linear` lists the specs assigned to you, including those that only exist on unmerged `exp/*` branches.
    When the captain assigns a Linear issue to you, firstmate prepares its spec (`new <slug> --from-linear SMA-<n>`, which takes `runner:` from the label) and pushes branch `exp/sma-<n>-<id>`; check out that branch and continue there.
1. **Propose your own idea** with `uv run --no-sync python devtools/experiments.py new <slug>`, which records `runner:` from `VLM_RUNNER`.
    Push branch `exp/<id>` and open the PR as in [experiment-workflow.md](experiment-workflow.md#the-pr); firstmate links it to a Linear issue if the captain wants one, and its branch name then gains the identifier.
1. **Never take someone else's experiment.**
    Work only on specs whose runner is you, and do not edit another runner's spec or branch.
    Claim an unassigned experiment (one whose runner is empty or `tillicum`) only when the captain tells you to in a comment on its PR: then set `runner:` to your name in the spec, quote the captain's comment in the Log, and push; firstmate's `sync` labels the issue for you, and if the captain had labeled it for another runner, that label wins and `sync` reports the conflict instead.

Discussion happens on the PR.
Ask your questions there; the captain answers there, or in Linear, in which case firstmate copies what you need onto the PR.

## Approval and running

The captain approves by moving the Linear issue to Approved.
Firstmate's `sync` copies that onto your PR as the `exp:approved` label, with a marked comment naming the approved head.
Do not launch before your PR carries `exp:approved` (or the captain wrote "approved" on the PR, which you record by hand in the Log).

Then follow [running-experiments.md](running-experiments.md) with your profile loaded:

1. Run `uv run --no-sync python devtools/experiments.py sync --no-linear` on your experiment branch; it moves the spec to `approved` and records the PR head as `commit:`.
    Commit and push that.
1. Launch from a checkout at `commit` with a clean tree, `REPO=$PWD VLM_CLUSTER=delta sbatch --output=<your log dir>/%j.out <your profile's account and partition options> devtools/<launcher>.slurm <args>`.
1. Set `cluster:` and list the jobs under `jobs:` in the spec, run `sync --no-linear` (it moves the spec to `running` once Slurm knows the jobs), commit, push, swap the PR label to `exp:running`, and leave a one-line PR comment.
    On a cluster without Slurm, give each launch an id in `jobs:` and move the status by hand (`running` once launched, `results` once every job finished).

Push after every stage change.
Firstmate reads your branch, not your cluster, so your pushed spec is the only way the captain's Linear issue learns that your jobs are running or finished.

## Reporting results

At the `results` stage, evaluate and write up exactly as on Tillicum: lead the spec's Results section with the answer, then one table, then caveats; fill the one-line `result:`; put small figures in `experiments/<id>/figures/`; push; label the PR `exp:results`; and comment on the PR asking the captain to review.
Firstmate's `sync` then posts your result line and a link to your Results section on the Linear issue.

Every result must say where it came from:

- The spec's `cluster:` names your profile, and its Run section names the venv (torch, CUDA and transformers versions), GPU model and count, and anything else your profile page lists as different from Tillicum.
- The launchers' `write_provenance` records the commit, the environment, and `cluster=<name> host=<host> gpus=<model>` in each run directory; keep those files with the outputs.
- CAPEval scores depend on the judge model and deployment, so record the judge model and API version you used.

Results from different clusters or hardware are not comparable by default: GPU kernels, precision support, GPU counts and library versions all move the numbers.
Never put runs from different clusters into one comparison without a matched anchor run, meaning one arm (usually the baseline) rerun on your cluster at the same commit and config whose numbers you compare with the Tillicum run first.
Without an anchor, compare arms only within your own cluster, and say so in the Results.

## Secrets

Use credentials issued to you for this work, never the captain's, and keep them in the environment or a git-ignored `.env` next to your checkout (`.env` is in `.gitignore`); never commit or print them.
Prefer separate, limited keys for each helper, so one can be revoked without affecting the captain's runs.

| Secret                                                                                                                         | Needed for                                                                | Recommendation                                                                                                                   |
| ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_DEPLOYMENT`, `CAPARENA_JUDGE_MODEL` | the CAPEval judge (`eval_capeval_judge.slurm` sources `.env` from `REPO`) | a key for a separate deployment of the same judge model, with a spending limit; or let firstmate judge your captions on Tillicum |
| `AZURE_SAS_TOKEN`                                                                                                              | streaming `msc://azure/...` data instead of a local copy                  | a read-only SAS token scoped to the one container, with an expiry date                                                           |
| `WANDB_API_KEY`                                                                                                                | only for `wandb sync` of the offline runs; the launchers log offline      | your own W&B project, or leave the runs offline                                                                                  |
| GitHub token                                                                                                                   | pushing branches and editing your PRs                                     | a fine-grained token limited to `leo1oel/small-vlm` (or your fork)                                                               |

No Hugging Face token is needed: the models in [clusters/data.md](clusters/data.md) are public, but the runs read them offline, so download them once on a node with network access.
