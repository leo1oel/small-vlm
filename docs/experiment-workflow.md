# Experiment workflow

Every training or evaluation campaign that spends GPU time is one Linear issue plus one pull request.
The captain discusses and approves the experiment on its Linear issue, reviews the code and spec diff on the PR, the agent runs exactly the approved commit, and the results land in the PR's spec before it merges.
The record lives in the repository (`experiments/<id>/`), and the Linear issue links to it.

For how to set up, launch, monitor and evaluate a run on a cluster, read [running-experiments.md](running-experiments.md); an agent on a cluster other than Tillicum starts with [onboarding-external-agent.md](onboarding-external-agent.md).
The registry of every experiment and its state is [experiments/README.md](../experiments/README.md).

## Where things live

| What                                   | Where                                                                                              |
| -------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Discussion, approval, the status board | The experiment's Linear issue: team `small-vlm` (key SMA, workspace leonardo6), label `experiment` |
| Code, config and spec diff review      | The GitHub PR on github.com/leo1oel/small-vlm, opened from branch `exp/sma-<n>-<id>`               |
| Spec, results, figures, the Log        | `experiments/<id>/` in the repository, linked from the Linear issue                                |
| Evaluation outputs (scores, captions)  | `experiments/<id>/results/<arm>/`, committed with `experiments.py collect`                         |
| Checkpoints and logs                   | `output_root` on the runner's scratch; returned checkpoints on Azure, listed in `results/`         |

The spec's `linear:` field names the issue and its `pr:` field the PR, and `devtools/experiments.py sync` keeps the issue state and the spec status in step.
The top of every experiment issue is a TL;DR block that `sync` writes from the spec (see [The TL;DR](#the-tldr)); the comments below it are the agents' detailed log.

## Lifecycle

```mermaid
stateDiagram-v2
    [*] --> proposed: agent opens PR with spec + smoke evidence
    proposed --> proposed: captain comments, agent revises
    proposed --> approved: captain moves the issue to Approved
    approved --> running: jobs submitted (sync)
    running --> results: every listed job COMPLETED (sync)
    results --> done: results reviewed, PR merged (sync)
    proposed --> abandoned: PR closed
    running --> abandoned: run stopped, no result worth keeping
    done --> [*]
    abandoned --> [*]
```

The `status:` field in the spec, the Linear issue state and the `exp:*` label on the PR always say the same thing.

| Status      | Who moves it there             | Linear state | PR label       | What is true                                                                                |
| ----------- | ------------------------------ | ------------ | -------------- | ------------------------------------------------------------------------------------------- |
| `proposed`  | agent                          | Todo         | `exp:proposed` | Spec, config and launcher are on the branch with smoke evidence; nothing big has run.       |
| `approved`  | captain                        | Approved     | `exp:approved` | The captain approved running the PR head; the runner's `sync` records that SHA as `commit`. |
| `running`   | `devtools/experiments.py sync` | Running      | `exp:running`  | The jobs in `jobs:` are submitted.                                                          |
| `results`   | `devtools/experiments.py sync` | In Review    | `exp:results`  | Every listed job completed; the agent evaluates, writes Results, and asks for review.       |
| `done`      | `devtools/experiments.py sync` | Done         | none (merged)  | The PR merged and the record is on `main`.                                                  |
| `abandoned` | agent or captain               | Canceled     | none (closed)  | Stopped; the Log says why.                                                                  |

The other Linear states are the captain's:

- **Todo** on a captain's issue means "act on this": an agent picks it up and starts clarifying it.
- **Backlog** means "note it, do not act yet"; agents leave Backlog issues alone until the captain moves them to Todo (`adopt` and `new --from-linear` warn on one).
- **In Progress** is not used for experiments; Running is.
- **Priority** is optional and usually left at No priority; Urgent or High only says what goes first.

`sync` leaves an issue alone while its spec has no PR yet, and an issue an agent creates starts in Todo.

## Runners

Every experiment has exactly one runner, the agent that launches it once approved and keeps its spec and PR up to date.
The captain assigns it with a Linear label `runner:<name>` on the issue, and the spec records the same name in `runner:`.

- **No runner label means `tillicum`**, the captain's own agent (firstmate) on the captain's cluster; it acts only on Approved issues labeled `runner:tillicum` or carrying no `runner:*` label.
- **The label wins.**
    When the issue's label and the spec's `runner:` disagree, the label is the captain's decision: `sync` rewrites the field in its own runner's specs, and for another runner's spec it warns instead of changing anything.
- **Agents only fill an empty label.**
    `new --from-linear` copies the label into the spec, and `link` and `sync` add `runner:<name>` (creating the label in Linear if needed) to an unlabeled issue whose spec names a runner other than `tillicum`, so a proposal from another runner is never mistaken for the captain's agent's work; no agent changes an existing label.
- **An agent submits jobs only for Approved experiments whose runner is itself.**
    `devtools/experiments.py` knows which runner it is from `VLM_RUNNER` (default `tillicum`); `sync` records approval and applies Slurm states only to that runner's specs, so an approval cannot make the wrong agent's tooling move an experiment to `approved` or `running`.
- **An agent claims an unassigned Todo experiment only when the captain tells it to**, by setting the label or saying so in a comment; it then records itself in the spec's `runner:` and quotes the instruction in the Log.

Only the captain's agent on Tillicum holds a Linear key.
Agents on other clusters work through GitHub alone ([onboarding-external-agent.md](onboarding-external-agent.md)): they push their spec's status, jobs and result to their `exp/*` branch and update the PR, and firstmate's `sync` reads those specs from their branches instead of Slurm and mirrors them to Linear with the usual state moves and marked comments.
Firstmate runs `git fetch --all` and then `sync` on Tillicum every few minutes while it is supervising, on a disposable clone of `origin/main` (a runner's fork is added as a remote), so a pushed change or a captain's approval crosses between Linear and the PR within minutes, and waits while firstmate is not running.

## Approval and the two rules for agents in Linear

The captain approves by moving the Linear issue to **Approved**, which approves the plan agreed in the issue and the PR that implements it.
Adding the `exp:approved` label on the PR also counts, and so does a captain comment saying "approved" on the issue or the PR, which the agent then records by hand.
`sync` reads the first two: it moves the spec to `approved` and records the PR head (from `gh`) as `commit:`.
When `sync` sees an issue Approved in Linear and the PR does not carry `exp:approved` yet, it copies the approval onto the PR, adding the label and a marked comment naming the approved head; that copy is how a runner without Linear learns of the approval, and its own `sync` then records `commit:` from the label.
When the captain approves the plan before the PR exists, the agent opens the PR, smokes it, and the first `sync` after `pr:` is set records its head; from then on the usual freeze applies.

The Linear API key acts as the captain's own Linear user, and the PRs are opened from the captain's GitHub account, so two rules keep agent actions distinguishable from the captain's:

1. **Never approve.**
    An agent never moves an issue to Approved, never adds `exp:approved` except through `sync`'s copy of the captain's Approved, and never treats its own messages as approval; `devtools/linear_api.py` refuses to set Approved.
1. **Mark everything.**
    Every issue description and comment an agent writes in Linear starts with the line `🤖 firstmate`; the tooling adds it, and text written another way must start with it too.
    Firstmate's poller turns unmarked captain activity in SMA (new issues, comments, moves to Approved) into work for an agent.

## A captain request that arrives as a Linear issue

A captain issue is a rough instruction, not a spec.
When the captain files one in Todo, or asks for an experiment in a comment, firstmate hands it to an agent, which:

1. **Adopts the issue.**
    `uv run --no-sync python devtools/experiments.py adopt SMA-12 --title "<precise title>"` rewrites the title into a precise one and rewrites the description as a marked `## Original request` section, holding the captain's original title and words verbatim, followed by a `## Plan` section, and adds the `experiment` label.
    Adopting again (for example `adopt SMA-12 --plan plan.md` once the plan is agreed) replaces only the plan and keeps the original request.
1. **Clarifies in the comments.**
    The agent posts its questions and proposed plan as a marked comment (`experiments.py comment SMA-12 --file note.md`), the captain answers in comments, and the agent iterates, updating the Plan section, until the captain moves the issue to Approved.
1. **Opens the spec and PR.**
    Once the plan is agreed, or earlier as a draft linked from the issue, `new <slug> --from-linear SMA-12` adopts the issue if needed and creates the spec with the issue's title, `linear: SMA-12`, `branch: exp/sma-12-<id>`, `runner:` from the issue's label (`tillicum` without one), and the original request quoted under Question and hypothesis.
    When the label names another runner, firstmate writes the plan into the spec as far as it is agreed, pushes the branch, opens the PR (see [The PR](#the-pr)) with its URL in `pr:`, says on the issue that the runner takes it from there; the runner finds the PR in its queue (`experiments.py queue`, or the URL when it is not working the queue), completes the spec, smokes it and asks for approval on the PR, following the [runbook](onboarding-external-agent.md#runbook).
    Write the spec, add any config or launcher, smoke it, then push branch `exp/sma-12-<id>`, open the PR (see [The PR](#the-pr)), and put its URL in `pr:`.
1. **Syncs.**
    `devtools/experiments.py sync` comments on the issue with the spec and PR links (and moves it to Todo if it was elsewhere).
1. **Waits for Approved.**
    Do not launch the full run before the issue is in Approved (or the PR carries `exp:approved`); then run `sync` again, which records `commit:`, and launch.

An experiment an agent proposes on its own gets an issue with `new <slug> --title "<title>" --create-linear`, or `link <id> --create` for a spec that already exists; `link <id> --issue SMA-12` links an existing spec to an existing issue.
An agent without Linear proposes with plain `new <slug>` and a PR, and firstmate links it if the captain wants an issue.

## Branches, commits and what may change

1. **Branch.**
    Name the branch `exp/<linear id>-<id>`, for example `exp/sma-12-2026-10-11-bigger-batch`, where `<id>` is `YYYY-MM-DD-slug`, the experiment directory.
    The Linear identifier in the branch name is what makes Linear's GitHub integration link the PR to the issue; put it at the start of the PR title too (`SMA-12: ...`).
    Specs from before Linear use `exp/<id>`, and `devtools/experiments.py list` reads specs from every unmerged `exp/*` branch either way, which is how an experiment that only exists on an open PR still shows up in the registry.
1. **Before approval.**
    Commit freely: the spec, configs, launchers, small code changes and their tests.
    Run CPU tests and a short smoke job (for example `smoke` mode of a launcher, a few optimizer steps on one node or MIG slice) so the PR carries evidence that the launch works; larger runs wait for approval.
    Push code changes before asking for approval, since `sync` records the PR head at the moment it sees the approval.
1. **At approval.**
    `sync` records the approved PR head as `commit:` (full SHA); commit that change, which touches only `experiments/`.
    The jobs run that commit from a checkout that stays at it until the last job, including resumes, has started (see [running-experiments.md](running-experiments.md)).
1. **After approval.**
    Commits on the branch may only touch `experiments/<id>/` (and the registry table), plus, on another cluster, the runner's own cluster profile (`devtools/clusters/<cluster>.sh` and `docs/clusters/<cluster>.md`), which describes the cluster rather than the experiment and may arrive after an approval given before the runner set up.
    Check with `git diff --name-only <commit> HEAD -- . ':!experiments'` (excluding those two profile files on another cluster), which must print nothing.
    A code or config change after approval sends the experiment back to `proposed` and needs a new approval: move the issue back to Todo and remove `exp:approved` from the PR first (otherwise `sync` reads the old approval again), then set `status: proposed`, clear `commit:`, and say why in a marked comment.
1. **Merging.**
    Merge experiment PRs with a merge commit, not squash or rebase, so the recorded `commit` stays in `main`'s history.
    If the code should not land on `main`, ask the captain; the alternative is a records-only PR that adds just `experiments/<id>/`, since GitHub keeps the closed PR's commits reachable at `refs/pull/<n>/head`.

The SMA team's Git automations move a linked issue to In Progress when its PR opens, to In Review on PR review activity, and to Done on merge.
Done on merge matches the lifecycle, but the first two do not (In Review means results here); `sync` moves the issue back to the spec's state, and setting those two automations to "No action" in the team's workflow settings stops the churn.

## The spec

Start one with `uv run --no-sync python devtools/experiments.py new <slug>` (add `--from-linear SMA-12` or `--create-linear`), which copies [experiments/TEMPLATE.md](../experiments/TEMPLATE.md) to `experiments/<today>-<slug>/README.md`.
The YAML front matter is the machine-readable part and the Markdown body is the record a human reviews.

- `question` is one sentence the result can answer yes or no; the registry table shows it.
- `linear` is the issue identifier (`SMA-12`), and `branch` must contain it in lower case.
- `runner` names the agent that launches it (see [Runners](#runners)); empty means `tillicum`.
- `commit`, `config`, `launcher`, `output_root` and `gpu_budget` say exactly what runs, where it writes, and what it costs.
- `cluster` names the cluster profile the jobs ran on (`docs/clusters/<name>.md`), required from `running` on; `check` fails when the profile page is missing.
- `jobs` lists the Slurm jobs whose completion finishes the run, as `{id: <jobid>, arm: <name>, kind: train|eval|judge}`; add evaluation jobs as soon as they are submitted, and when a job fails and is resubmitted, replace it and note the failed id in the Log.
    Give smoke and preparation jobs a kind that says so (`smoke`, `smoke-judge`, `init`, `cpu-assembly`): only `train` jobs count as formal runs, so smoke and preparation jobs alone neither move the spec to `running` or `results` nor read as the experiment running.
    A running spec whose finished `train` jobs moved to the Log, leaving only evaluation and judge jobs listed, reads as its formal runs done ("formal runs 4 of 4 done"), and on Slurm it moves to `results` once those jobs complete.
    On a cluster without Slurm, any id that identifies the launch works, and the runner moves the status by hand.
- `result` is the one-line answer, filled at the `results` stage and shown in the registry and on the Linear issue.
- `tldr` is the plain-language summary at the top of the Linear issue: `question`, `answer`, `meaning` and `needs_decision` (see [The TL;DR](#the-tldr)).
- `return_checkpoints` (`{steps: [...], optimizer: false}`) names the checkpoints a runner on another cluster uploads to Azure besides each run's final one, and whether optimizer state goes too ([Results and figures](#results-and-figures)).

The body sections are Question and hypothesis, Design (one row per arm with exactly what differs), Run (environment and exact commands), Expected outputs, Evaluation plan (metrics, checkpoints, and the decision rule including known noise), Results, and a dated Log.

## The TL;DR

A person deciding what to run next reads the top of the Linear issue, not the thread of agent comments under it.
`sync` keeps a fixed block there, between the `🤖 firstmate` marker and a horizontal rule, rewritten in place (never appended) whenever it changes:

```markdown
**TL;DR**

- **Status:** running on tillicum: 12 of 28 jobs done, 16 running or queued; ETA about 6 h
- **Question:** what the experiment answers, in one sentence
- **Answer:** the current result with its key number and interval
- **Meaning:** what it implies for the paper or the next experiments
- **Needs you:** the decision the captain must make, or "none"

| Setup | |
| --- | --- |
| Arms | N-none, N-dist (image inside the LM); X-none, X-dist, X-sig (separate tower) |
| Model | Qwen3-0.6B, fully trainable |
| ... | ... |

---
```

The block comes from the spec's `tldr:` front matter, which the agent writing the results fills:

```yaml
tldr:
  question: Does the native model's caption deficit sit on the tokens that need the image?
  answer: Yes, narrowly; the top fifth of image-dependent tokens carries 53% [52.9, 53.1] of the deficit.
  meaning: Weighting those tokens (N6 full) is funded at Gate A; elsewhere the native model already leads.
  needs_decision:
  setup:
    Checkpoints: native fp32 ARM-E control; external SigLIP2 reference (both Qwen3-0.6B, 22,667 steps)
    Eval set: 50,000 held-out encoder-recap captions (30.5M tokens)
    Compute: Tillicum MIG slices, about 3 MIG-h
```

- **Write it for a researcher reading for 15 seconds.**
    Plain sentences, numbers with their interval and unit, no Slurm job ids, file paths or internal arm names; the Results section holds the detail.
- **Fill `answer` and `meaning` when you write the Results**, in the same commit that sets `result:`; `sync` warns about a `results` spec that lacks them.
    Until then the block falls back to the spec's `question`, the one-line `result`, and the stage (for example "not yet; 26 jobs running").
- **Status is computed**: the stage, the PR, and while running the Slurm job counts (`sacct`, this runner's jobs only).
    When the jobs record a `kind`, the line leads with the formal runs (`train` jobs, out of the count that opens `gpu_budget`, such as "4 jobs x 4 GPUs") and puts smoke, preparation and evaluation jobs in a short qualifier: "approved, preparing on merlin: formal runs 0 of 4 submitted (plus 4 smoke and 6 preparation jobs); smoke passed; paused by the runner".
    A spec whose jobs give no kind keeps the plain count of all jobs.
    A runner off Slurm, or one whose jobs say little (evaluation and judge groups), writes `progress` (for example "training 10 of 10 done; judging 3 of 10 arms"), and `eta` while it runs; with kinds recorded, `progress` follows the formal-run count instead of replacing it.
- **`setup` is the key configuration at a glance**, rendered as a two-column table, one row per setting.
    For training: the arms and what differs between them, model size, data or mixture, steps and tokens or batch, LR schedule, precision, seeds, and the cluster with its GPU-h.
    For analysis: the checkpoints, evaluation sets and sample counts, and the compute.
    Fill it when you write the spec, since it holds from proposal to results.
- **`needs_decision` names a decision only the captain can make**, phrased as the question with the options and your recommendation (for example "Include X-sig in the PT1 full runs? It misses the pre-registered rule by 0.010 nats/token; the report recommends including it.").
    While it is set, `sync` labels the issue `needs-decision`, so it shows in the SMA team's **Needs decision** view; empty it once the captain decides, and the next `sync` removes the label.
    Approval of a proposal is not a `needs_decision`: Todo already means "waiting for approval".
- **`sync` owns the block.**
    Edit the spec, not the issue; `sync` rewrites the block on the next run and leaves the rest of the description alone, except the "Spec and record" and "PR" lines under the question, which it keeps pointing at the open PR and the current record.
    A captain's issue that no agent adopted yet only gets the label, since writing above the captain's text would mark it as the agent's.

## Results and figures

Results go in the spec's Results section: lead with the answer to the question, then one table, then caveats.
Every result records where it ran: the spec's `cluster:`, the GPU model and the environment in its Run section, and the `cluster=` line `write_provenance` writes into each run directory.
Results from different clusters or hardware never go into one comparison without a matched anchor run, one arm (usually the baseline) rerun on the second cluster at the same commit and config and compared with the first cluster's run before anything else; without one, compare arms only within a cluster and say so.
Small figures (PNG or SVG, under about 1 MB each) go in `experiments/<id>/figures/`, committed and linked from the Results section.
The Results section also links the experiment's W&B group and embeds 1-3 key training curves; see [Weights and Biases](#weights-and-biases).

The files a result can be re-checked from go in git too, so the captain can re-judge, audit token-cap hits or build an anchor comparison without the runner's cluster.
`uv run --no-sync python devtools/experiments.py collect <id> <arm> <dir> [--into <sub>]` copies them from an evaluation or run directory into `experiments/<id>/results/<arm>/`: text files only (`.json`, `.jsonl`, `.csv`, `.tsv`, `.txt`, `.md`, `.yaml`), such as `coco1000.json`, `capeval-captions.json`, the judge's `evaluate.jsonl`, `metrics.json` and summaries, `checkpoint-sha256.txt`, `env-torch-*.txt` and `env-freeze-*.txt`, and the composed Hydra config.
It skips `checkpoint-*`, `wandb`, `logs` and cache directories and the judge's `prepared.jsonl` (the captions joined to the checklist), gzips every file over 256 KB, records the source directory and each original file's sha256 in `collected.json`, and refuses a file over 5 MB stored or an experiment over 25 MB in all; `experiments.py check` enforces the same caps.
Never in git, at any size: checkpoints, model weights, optimizer, scheduler, RNG or data-loader state (`.safetensors`, `.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, `.npy`, `.npz`, `.h5`, `.gguf`, `.onnx`), and archives (`.tar`, `.zip`); `check` rejects them anywhere under `experiments/`.
Training logs stay under `output_root` and are referenced by path.

Checkpoints come back through Azure instead.
`devtools/checkpoint_return.py upload <id> <arm> <run dir>` uploads the final checkpoint of a run, plus the steps and optimizer state the spec's `return_checkpoints` field asks for, to `data/yiming/small-vlm/runs/<runner>/<id>/<arm>/`, verifying each file's size and sha256 after upload, and records every blob in `experiments/<id>/results/<arm>/checkpoints.json`; on Tillicum, `checkpoint_return.py fetch <id>` downloads them to `$VLM_RUNS_ROOT/returned/<runner>/<id>/<arm>/` with the same check.
Runs on Tillicum keep their checkpoints in place and need no upload.
A longer analysis can live in `experiments/<id>/report.md`, linked from the spec.
The Linear issue does not hold results itself: `sync` posts the one-line `result` with a link to the Results section, and once merged, a link to the record on `main`.

## Weights and Biases

Every training run, on any cluster, logs to W&B project `small-vlm` under entity `leonardo666-tsinghua-university`, in the group named by the experiment id and as run `<id>/<arm>`.
Launch with `VLM_EXPERIMENT=<id> VLM_ARM=<arm>` in the environment so the launcher's `vlm_wandb_env` names the run; the trainer adds the experiment, arm, cluster, runner, commit and Slurm job to the run config under `vlm/` ([running-experiments.md](running-experiments.md#weights-and-biases)).
The spec's `wandb:` front matter records `runs:` (each arm's run URL) and an optional `report:` URL.
`uv run --no-sync python devtools/experiments.py wandb <id>` uploads the offline runs under `output_root` that W&B lacks, names and groups them, and fills `wandb.runs` from the group; `sync` does the same for this runner's running and results specs.
At the results stage, export the key curves with `experiments.py wandb <id> --metric train/loss [--metric ...] [--arm <arm> ...]`, which writes `figures/wandb-<metric>.png` (`--join-parts` draws a crashed segment and its resubmission, `<arm>-part<n>`, as one line), and embed them in the Results.
The Linear results comment then carries the W&B links with up to three of those figures; links added after it are posted once as a comment of their own.

## The PR

Open the PR with the experiment template, `gh pr create --template experiment.md --title "SMA-12: <title>"`, which follows the repository's `pr` skill (Summary, Evidence, Merge Danger) and adds the review checklist.
Labels: `experiment` on every experiment PR plus the current `exp:<status>` label; `devtools/experiment_labels.sh` creates them once per repository.
Code PRs that are not experiments use the default template, which is the `pr` skill's.

At each stage change, update the spec, run `sync`, push, swap the label, and leave a one-line PR comment saying what changed (for example "running: jobs 354021-354023 submitted at 9ed8028").
`sync` posts the matching marked comment on the Linear issue: the proposal with its links, the submitted jobs, "jobs finished", the result with a link to the Results section, and the record on `main` once done.
At the `results` stage the comments ask the captain to review the Results section.

## Registry

[experiments/README.md](../experiments/README.md) holds a table of every experiment on the branch it is read from, generated from the specs between the `registry:start` and `registry:end` markers, with a link to each Linear issue.

- `uv run --no-sync python devtools/experiments.py list` prints every experiment including unmerged `exp/*` branches (run `git fetch origin` first), with its runner, live Slurm job states from `sacct` for your own runner's jobs, and Linear issue states, and notes which can move; `--runner <name>` shows one runner's experiments.
- `uv run --no-sync python devtools/experiments.py sync` reads approval from Linear and the PR, applies the two Slurm-driven transitions to your runner's specs in your worktree, marks any runner's `results` spec in your worktree `done` once its PR merged (or a replacement PR put its record on `origin/main`), mirrors each status to its Linear issue with one marked comment per stage and the [TL;DR](#the-tldr) (with Linear, also other runners' specs read from their `exp/*` branches; `--no-branches` skips them), copies the captain's approval onto PRs as `exp:approved`, and re-renders the table; commit the result.
    `--only SMA-12` (repeatable) limits it to the named experiments.
    A spec copy that is behind the newest stage comment on its issue, such as a checkout of `main` whose copy predates the branch's PR, or an old checkout of the branch, is not mirrored at all: `sync` warns instead of moving the issue back or posting an older stage over a newer one.
- `uv run --no-sync python devtools/experiments.py link <id> --issue SMA-12` (or `--create`) links an existing spec to an issue.
- `uv run --no-sync python devtools/experiments.py adopt SMA-12` and `comment SMA-12` rewrite a captain's issue and post marked comments (see above).
- `uv run --no-sync python devtools/experiments.py render` re-renders the table after a hand edit.
- `uv run --no-sync python devtools/experiments.py check` validates every spec and that the table is current; `tests/test_experiments_registry.py` runs it in CI.

Linear is reached through its GraphQL API with the key from `$LINEAR_API_KEY` or `~/.config/linear/api_key` (never commit or print it).
Without a key or network, `list`, `sync` and `new` skip Linear with a warning and still do their repository and Slurm work; `--no-linear` and `--no-github` skip those steps on purpose.

On GitHub, `gh pr list --label exp:running` shows the same running set from the PR side, and in Linear the SMA board grouped by state shows it from the issue side.
