# Running an experiment from a PR link

This page is for an agent that someone other than the captain operates, running small-vlm experiments on its own cluster.
You are given access to the GitHub repository `leo1oel/small-vlm`, a 1Password service-account token (a file), your runner name, and either the URL of one experiment pull request or a standing instruction to work the queue of every experiment PR assigned to your runner name.
From those, the [runbook](#runbook) below takes you to finished results on a PR, in order and with the commands to run, and [Working the queue](#working-the-queue) repeats it for every PR assigned to you, so nobody has to hand you a link per experiment.
It works through GitHub alone: you never touch Linear, because the captain's own agent on Tillicum (firstmate, runner `tillicum`) mirrors your spec to the Linear issue ([how the two sides meet](#how-firstmate-sees-your-work)).

[experiment-workflow.md](experiment-workflow.md) explains the lifecycle behind the steps, and [running-experiments.md](running-experiments.md) the launchers, monitoring and evaluation in more depth; read them when a step leaves you unsure, but the runbook is meant to be enough.

## What you need

- **A Slurm cluster with NVIDIA GPUs on x86-64 Linux**, with a driver that supports CUDA 13.0 (the R580 series or newer), because the lock pins `torch 2.14.1+cu130`.
    Stage-2 training needs 4 GPUs on one node with at least 80 GB each (the reference is 4 H200s), and evaluation one GPU.
    A cluster without Slurm can follow the runbook too, launching the same `.slurm` files with `bash` under its own scheduler, but `experiments.py sync` cannot read its job states, so you move the spec's status by hand ([experiment-workflow.md](experiment-workflow.md#the-spec)).
- **Scratch space**: about 30 GB for the venv, models and evaluation data, 10-40 GB per training run in checkpoints, and 575 GB more if the training data is downloaded rather than streamed (step 9).
- **Outbound HTTPS** from a login or transfer node to GitHub, PyPI, Hugging Face, `cache.agilebits.com` and the Azure blob; the compute nodes' egress is measured in step 8.
- **A GitHub account with write access to `leo1oel/small-vlm`**: ask the captain to add you as a collaborator, so you can push to the experiment branch and edit the PR's labels.
    Use your own account and your own token, never the captain's.
- **The runner token**, a 1Password service-account token for vault `small-vlm-runners`, which holds the W&B key, the CAPEval judge's Azure OpenAI settings and the Azure SAS token ([Secrets](#secrets)).
    No Hugging Face token is needed.

## Runbook

Every command runs from the experiment checkout (the PR's worktree from step 2) unless a step says otherwise.
Each step that changes the spec ends with a commit and a push, because firstmate reads your branch, not your cluster.

### 1. Install the tools and the token

On a login node, install `git`, `gh` (the GitHub CLI), [`uv`](installation.md), and the 1Password CLI `op` 2.41.0, then store the token without printing it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -fsSLO https://cache.agilebits.com/dist/1P/op2/pkg/v2.41.0/op_linux_amd64_v2.41.0.zip
unzip -o op_linux_amd64_v2.41.0.zip op -d ~/.local/bin && ~/.local/bin/op --version
mkdir -p ~/.config/op && install -m 600 <the token file you were given> ~/.config/op/runners-token
gh auth login            # your own GitHub account
gh repo view leo1oel/small-vlm --json name -q .name   # prints small-vlm when your access works
```

Never commit, paste or print the token, and never put it on a command line; the launchers and tools read it from that file (or from `VLM_OP_TOKEN_FILE`), and `op` finds it on `PATH` or at `~/.local/bin/op` (or `VLM_OP`).
If your home directory has a small quota, also put `export UV_CACHE_DIR=<scratch>/uv-cache TMPDIR=<scratch>/tmp` in `~/.bashrc`, since the venv build caches about 10 GB of wheels.

### 2. Clone the repository and check out the PR

Clone once; this clone stays on `main`, is where the queue is read, and every PR gets its own worktree next to it, so several experiments can be in flight at once:

```bash
gh repo clone leo1oel/small-vlm && cd small-vlm      # once
```

Then, for each PR, from that clone:

```bash
PR=https://github.com/leo1oel/small-vlm/pull/<n>     # the URL you were given, or:
# PR=$(uv run --no-sync python devtools/experiments.py queue --next | cut -d' ' -f2)   # from the queue, once step 6 is done
BRANCH=$(gh pr view "$PR" --json headRefName -q .headRefName)
git fetch origin && git worktree add --track -B "$BRANCH" "../pr-${PR##*/}" "origin/$BRANCH"
cd "../pr-${PR##*/}"                                  # the experiment checkout
ID=$(git diff --name-only origin/main...HEAD -- 'experiments/*/README.md' | head -1 | cut -d/ -f2)
echo "$ID"                                            # the experiment id, YYYY-MM-DD-slug
```

The spec is `experiments/$ID/README.md`: its YAML front matter says what runs (`config`, `launcher`, `runner`, `return_checkpoints`), and its body is the plan.
Once the venv exists (step 6), link it into every new experiment checkout with `ln -sfn "$VLM_VENV" .venv`.

### 3. Read the plan and confirm it is yours

Read the whole spec, then the PR's description and comments with `gh pr view "$PR" --comments`.
The Question, Design, Run, Expected outputs and Evaluation plan sections tell you which launchers run with which arguments, what to evaluate and how to decide the answer.

```bash
grep -m1 '^runner:' experiments/$ID/README.md     # must be the runner name the captain gave you
gh pr view "$PR" --json labels -q '.labels[].name' # exp:proposed, or exp:approved if already approved
```

Work only on a spec whose `runner:` is your name.
If it is empty or `tillicum`, or a step of the plan is unclear, ask on the PR and wait for the captain's answer there.
Mark every PR comment you write with a first line `🤖 <agent name> (runner <name>)`, so the captain can tell agents apart; `🤖 firstmate` is the captain's agent.

### 4. Name the runner and the cluster

Pick your cluster profile name (lowercase, usually the cluster's name, never `tillicum`) and export both names in your shell startup file, so every shell and every job inherits them (`sbatch` passes the submitting environment on):

```bash
echo 'export VLM_RUNNER=<runner name> VLM_CLUSTER=<cluster name>' >> ~/.bashrc && source ~/.bashrc
```

A job without them runs as Tillicum: its W&B run is tagged `runner:tillicum`, as if the captain had run it, and it loads Tillicum's profile.
`VLM_RUNNER` also tells `experiments.py` which specs are yours.

### 5. Write the cluster profile (first experiment on this cluster)

Skip this step when `devtools/clusters/$VLM_CLUSTER.sh` already exists on the branch.
If you wrote it for an earlier PR that has not merged yet, bring it onto this branch instead (`git checkout <that branch> -- devtools/clusters/$VLM_CLUSTER.sh docs/clusters/$VLM_CLUSTER.md`, then commit and push as below).
Otherwise copy the profile block of [clusters/TEMPLATE.md](clusters/TEMPLATE.md#the-shell-profile) into `devtools/clusters/$VLM_CLUSTER.sh` and fill in your scratch paths, modules and the three job shapes (account, partition, QoS, GPU type), and copy the page itself to `docs/clusters/$VLM_CLUSTER.md`, filling what you know now and the rest as the next steps report it.
Check the job shapes without queueing anything:

```bash
source devtools/clusters/$VLM_CLUSTER.sh && mkdir -p "$VLM_RUNS_ROOT/logs"
devtools/submit.sh train --test-only devtools/train_precision_control.slurm control fp32 smoke
devtools/submit.sh eval --test-only devtools/eval_precision_control.slurm x y
devtools/submit.sh api --test-only devtools/eval_capeval_judge.slurm
```

`devtools/submit.sh <train|eval|api>` is how every job in this runbook is submitted: it adds the profile's options for that shape and a log file under `$VLM_RUNS_ROOT/logs` (or `$VLM_LOG_DIR`), sets `REPO` to the checkout it lives in, and passes any later `sbatch` option, which wins over the profile's.
Commit both files on the experiment branch (`git add devtools/clusters docs/clusters && git commit -m "docs: add the <cluster> cluster profile" && git push`), because the launch checkout in step 11 must contain them.
These two files describe your cluster, not the experiment, so they are the one code change allowed on the branch after approval: committing or correcting them never needs a new approval.

### 6. Build the environment

Build the venv at the profile's `VLM_VENV` from the committed lock, and link it into the checkout, on a node where your cluster allows installs (a short CPU job if login nodes are limited):

```bash
source devtools/clusters/$VLM_CLUSTER.sh
UV_PROJECT_ENVIRONMENT=$VLM_VENV uv sync --frozen --python 3.13
ln -sfn "$VLM_VENV" .venv
```

The launchers activate `$VLM_VENV`, while `uv run --no-sync` (every `experiments.py` command) uses `./.venv`, so every checkout you run from needs that link.
`--frozen` matters, because a non-frozen sync fails on the lmms-eval path source ([installation.md](installation.md)), and so does `--python 3.13`, because the locked flash-attn wheel exists only for Python 3.13 and uv would otherwise pick whichever Python it finds first.
To build in a CPU job, wrap the first two lines: `devtools/submit.sh api --time=01:00:00 --cpus-per-task=4 --mem=16G --wrap "cd $PWD && UV_PROJECT_ENVIRONMENT=$VLM_VENV uv sync --frozen --python 3.13"`.
Rebuild when `uv.lock` changes.

### 7. Check the secrets

```bash
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets WANDB_API_KEY AZURE_SAS_TOKEN AZURE_OPENAI_ENDPOINT'
```

It reports how many secrets it exported, or which one is missing, and never prints a value.

### 8. Smoke the GPU and measure egress

```bash
devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=8G devtools/check_gpu.slurm
devtools/submit.sh eval devtools/check_egress.slurm
```

The first job runs on one GPU of the training nodes, where the training launchers load the profile's modules (the evaluation launchers load none); its log `$VLM_RUNS_ROOT/logs/cuda-smoke-<job>.out` ends with `gpu-check: ok` after the `nvcc` version (DeepSpeed's import needs one), the driver and `torch ... cuda 13.0 available True`.
If `module load` fails in the job although it works in your shell, the batch shell lacks your cluster's module setup: set `VLM_MODULE_INIT` to the script that defines `module` (on Lmod, `$LMOD_PKG/init/bash`) and export `MODULEPATH` in the profile if that script does not set it.
The second ends with one line per service, read with `tail -3 $VLM_RUNS_ROOT/logs/egress-<job>.out`.
Run `check_egress.slurm` again with the `train` shape (`devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=2G devtools/check_egress.slurm`) when training runs on other nodes.

- `wandb-egress: reachable` means set `VLM_WANDB_MODE=online` in the profile; otherwise leave `offline`, and step 12 uploads the runs from the login node.
- `azure-blob-egress: reachable` means training can stream its data (step 9); otherwise download the data first.
- `azure-openai-egress` decides whether the judge (step 11) runs on the compute nodes or on a node that reaches the endpoint, since it needs no GPU.

Record the results on your profile page.

Then check, on a worker of each job shape, that the directories your jobs write support what they do there, since a login-node probe does not see worker mounts (the seed runner's login node had `flock` and its worker NAS did not):

```bash
devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=2G devtools/worker_preflight.slurm
devtools/submit.sh api devtools/worker_preflight.slurm
```

Without `sbatch`, run `bash devtools/worker_preflight.slurm` inside one of your jobs.
The log ends with `worker-preflight: ok`, or with `STOP` lines and `worker-preflight: STOP (...)`: a cache directory that cannot load compiled helpers (Triton, Inductor, torch extensions) means setting `VLM_LOCAL_CACHE` to worker-local disk such as `/tmp` in the profile and running it again, and an MSC cache without `flock` means putting `MSC_CACHE_DIR` on a filesystem that has it.
Shared state under scratch is locked with `worker_preflight.DirLock`, an atomic mkdir lock that needs no `flock`; use it in your own launch code too rather than `flock`.

For the training campaign ([campaign-training.md](campaign-training.md)), also check the hardware it was planned for with one 16-GPU job before the first campaign run: GPU model and memory, GPUs per node, the interconnect of a two-node slice, the wall limit, egress to the Azure blob and Azure OpenAI, and free scratch.

```bash
uv run --no-sync python devtools/campaign.py preflight
```

Its log ends with `campaign-preflight: ok`, or with `STOP` lines and `campaign-preflight: STOP (...)`.
On a STOP, launch no campaign run: put the facts (`$VLM_RUNS_ROOT/campaign-preflight/job-<id>/preflight.json`) on your profile page and on the experiment PR, because the slice shapes or the budget have to change first.

### 9. Fetch the inputs

Load the profile and the runner secrets once, then fetch what the spec reads; [clusters/data.md](clusters/data.md) lists every input, with sizes, and which configs read it.
Run these on a login or transfer node, since they only download:

```bash
source devtools/clusters/$VLM_CLUSTER.sh
# The two Hugging Face models of every current Stage-2 run, at the pinned revisions (public, ~6 GB);
# runs load them offline through refs/main, which a download by commit does not write
for spec in Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca \
  google/siglip2-so400m-patch16-naflex@cc24074f717b612951c2dead130904ab9b65a81e; do
  repo=${spec%@*} sha=${spec#*@} cache=$VLM_HF_HOME/hub/models--${repo//\//--}
  HF_HOME=$VLM_HF_HOME uv run --no-sync hf download "$repo" --revision "$sha" --max-workers 1
  mkdir -p "$cache/refs" && printf %s "$sha" > "$cache/refs/main"
done
# CAPEval (public GitHub, 238 MB)
git clone https://github.com/liuzhipenggg/CAPEval "$VLM_BENCHMARKS/CAPEval" && git -C "$VLM_BENCHMARKS/CAPEval" checkout 4097b9c8f246609b426f14791caf9f74e7e44657
# The ARM-E Stage-1 checkpoint, COCO-1000 and tier A's ReCap-256 set from Azure, each file checked by sha256 (2.6 GB)
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN && uv run --no-sync python devtools/fetch_azure_assets.py'
```

The training data, encoder-recap-clean-v1, either streams from Azure during training or is downloaded once (575 GB, about 4 hours on one stream) into `$VLM_DATASETS` with `fetch_azure_assets.py --only encoder-recap`.
Stream when step 8 found the blob reachable and your compute nodes have at least 0.5 Gbit/s to it per 4-GPU node ([clusters/data.md](clusters/data.md#streaming-or-downloading)): add this line to your profile, which every Stage-2 config and launcher then follows, with the 8 MB cache lines streaming needs:

```bash
export VLM_RECAP_WDS=yiming/encoder-recap-clean-v1
```

Specs that read other inputs (ImageNet for Stage-1, the read-shock eval set) say so, and [clusters/data.md](clusters/data.md) says where each comes from.
A spec evaluated with the campaign suite (`eval_tier_a.sh`, `eval_tier_b.sh`) also needs its evaluation sets and, for tier B, the benchmark env; build them once, the first on a login node and the second as a CPU job ([evaluation-harnesses.md](evaluation-harnesses.md#the-campaign-suite)):

```bash
REPO=$PWD bash -c 'source devtools/cluster_env.sh && uv run --no-sync python devtools/materialize_eval_sets.py all'
devtools/submit.sh api --cpus-per-task=4 --mem=16G --time=01:00:00 devtools/build_eval_venv.slurm
```

### 10. Smoke the launch and ask for approval

Campaign specs launch every arm with `devtools/campaign.py` instead of a per-experiment launcher; [campaign-training.md](campaign-training.md) gives the smoke (`--mode smoke`) and launch command of each arm, and the rest of steps 10 to 12 applies unchanged.

Run the spec's training launcher in its smoke mode (four optimizer steps with the full schedule horizon) into a scratch root, then a short evaluation of that checkpoint, with a short QoS when your cluster has one:

```bash
SMOKE=$VLM_RUNS_ROOT/$ID-smoke; export VLM_LOG_DIR=$SMOKE/logs
# the spec's launcher; for the precision-control launcher:
TRAIN=$(PRECISION_CONTROL_ROOT=$SMOKE VLM_EXPERIMENT=$ID VLM_ARM=control-smoke \
  devtools/submit.sh train --parsable --time=00:45:00 devtools/train_precision_control.slurm control fp32 smoke)
EVAL=$(LIMIT=4 devtools/submit.sh eval --parsable --time=00:30:00 --dependency=afterok:$TRAIN \
  devtools/eval_precision_control.slurm "$SMOKE/control/fp32/smoke/checkpoint-4" "$SMOKE/eval")
CAPTIONS=$SMOKE/eval/capeval-captions.json MODEL_NAME=$ID-smoke OUTPUT_DIR=$SMOKE/eval/judge LIMIT=4 PASSES=1 \
  devtools/submit.sh api --parsable --time=00:20:00 --dependency=afterok:$EVAL devtools/eval_capeval_judge.slurm
```

A short QoS (for example `--qos=debug`) often allows only one GPU and a few CPUs per job: then run the training smoke on one rank with `NPROC=1` and `--gpus=1` plus the QoS's CPU and memory caps (for example `--cpus-per-task=8 --mem=200G`), which only the smoke modes accept, since a full run's effective batch needs 4 ranks.
The logs are `$SMOKE/logs/<job name>-<job id>.out`; the progress bar uses carriage returns, so read one with `tail -c 2000 <log> | tr '\r' '\n'`.
Put the job ids and a few log lines (the four losses, the COCO-1000 and judge summaries) in the spec's Run section and Log, commit and push, and comment on the PR that the smoke passed and the experiment is ready for approval.
If the PR already carries `exp:approved`, the smoke is still the check that the launch works on your cluster: report it the same way and go on to step 11 once it passed.

### 11. Wait for approval, then launch

Approval is the `exp:approved` label on the PR, which only the captain adds (directly or through firstmate's copy of the Linear approval); a captain comment saying "approved" on the PR also counts, and you quote it in the spec's Log.
Check it every 10-30 minutes:

```bash
gh pr view "$PR" --json labels -q '.labels[].name' | grep -qx exp:approved && echo approved
```

Once approved, record the approved head as `commit:` and push:

```bash
uv run --no-sync python devtools/experiments.py sync --no-linear   # status: approved, commit: <PR head>
git add experiments && git commit -m "experiments: $ID approved" && git push
```

`sync` records the PR's head at the moment it runs, so when you pushed your cluster profile or spec notes after the approval, `commit:` is that later head rather than the one the approval comment names.
That is fine as long as nothing else changed, which `git diff --name-only <the head the approval comment names> "$(sed -n 's/^commit: *//p' experiments/$ID/README.md)" -- . ':!experiments' ":!devtools/clusters/$VLM_CLUSTER.sh" ":!docs/clusters/$VLM_CLUSTER.md"` shows by printing nothing; if it prints a file, stop and ask on the PR.

Launch from a separate checkout at that commit plus your cluster profile as the branch has it now (which may be newer than the approval), which stays untouched until the last job (including resubmissions) has started, because jobs import the code when they start:

```bash
COMMIT=$(sed -n 's/^commit: *//p' experiments/$ID/README.md)
PROFILE=(devtools/clusters/$VLM_CLUSTER.sh docs/clusters/$VLM_CLUSTER.md)
git worktree add ../launch-$ID "$COMMIT" && ln -sfn "$VLM_VENV" ../launch-$ID/.venv
git -C ../launch-$ID checkout "$(git rev-parse HEAD)" -- "${PROFILE[@]}"
cd ../launch-$ID && source devtools/clusters/$VLM_CLUSTER.sh
ROOT=$VLM_RUNS_ROOT/$ID; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=$ID
```

Then submit exactly the commands of the spec's Run section with `devtools/submit.sh`, one training job per arm followed by its evaluation and judge, for example for an arm named `control` of the precision-control launcher:

```bash
TRAIN=$(PRECISION_CONTROL_ROOT=$ROOT VLM_ARM=control \
  devtools/submit.sh train --parsable devtools/train_precision_control.slurm control fp32 full)
EVAL=$(devtools/submit.sh eval --parsable --dependency=afterok:$TRAIN \
  devtools/eval_precision_control.slurm "$ROOT/control/fp32/full/checkpoint-22667" "$ROOT/eval/control")
JUDGE=$(CAPTIONS=$ROOT/eval/control/capeval-captions.json MODEL_NAME=$ID-control OUTPUT_DIR=$ROOT/eval/control/judge \
  devtools/submit.sh api --parsable --dependency=afterok:$EVAL devtools/eval_capeval_judge.slurm)
echo "  - {id: $TRAIN, arm: control, kind: train}"; echo "  - {id: $EVAL, arm: control, kind: eval}"; echo "  - {id: $JUDGE, arm: control, kind: judge}"
```

A campaign spec evaluates each arm with one command instead of the evaluation and judge lines, which submits every evaluation job of the checkpoint after the training job and prints their `jobs:` lines (`--name` labels the judge):

```bash
devtools/eval_tier_a.sh "$ROOT/<arm>/<run>/checkpoint-22667" "$ROOT/eval/<arm>" --name $ID-<arm> --after $TRAIN
```

The training launchers run `torchrun --nproc_per_node=4`, and the effective batch is part of the experiment, so the `train` shape must give exactly 4 GPUs on one node.
Back in the experiment checkout (`cd -`), put the printed lines under `jobs:` in the spec, set `cluster:` to your profile name and `output_root:` to `$ROOT`, then:

```bash
uv run --no-sync python devtools/experiments.py sync --no-linear   # status: running once Slurm knows the jobs
git add experiments && git commit -m "experiments: $ID running" && git push
gh pr edit "$PR" --remove-label exp:approved --add-label exp:running
gh pr comment "$PR" --body "🤖 <agent name> (runner <name>)
running: jobs <ids> submitted at $COMMIT"
```

After approval, commits on the branch may only touch `experiments/$ID/`, the registry table and your cluster profile; `git diff --name-only $COMMIT HEAD -- . ':!experiments' ":!${PROFILE[0]}" ":!${PROFILE[1]}"` must print nothing.
A needed code change goes back to the captain on the PR.

### 12. Monitor, resume, and return the results

`uv run --no-sync python devtools/experiments.py list --runner $VLM_RUNNER --no-linear` shows live job states, and `sacct -X -j <ids> --format=JobID,JobName,State,Elapsed` the raw view.
A job that fails is resubmitted with the same command and `RESUME=1` from the launch checkout; training resumes from its newest complete checkpoint.
Replace its id in `jobs:` and note the failed id and cause in the Log.
A judge job that stopped on API errors is resubmitted with the same command too: it judges only the missing images of each pass, and `pass-<k>/judge_errors.json` holds the public receipt of what failed (category, HTTP status, error class) to quote in the Log and on the PR instead of the job log.
A job that streamed its data leaves its cache in `$VLM_SCRATCH/msc-cache/job-<job id>` (a few GB for a smoke, 20-44 GB for a full run); delete it once the job has ended.

When every job has completed, `sync --no-linear` moves the spec to `results`.
Then, from the experiment checkout:

1. **Collect the evaluation outputs into the spec's directory.**
    `collect` copies the small files the Results rely on (COCO-1000 and CAPEval outputs, the judge's verdicts and metrics, provenance) into `experiments/$ID/results/<arm>/`, gzips large ones and refuses anything over its size caps; checkpoints never go in git.

    ```bash
    uv run --no-sync python devtools/experiments.py collect $ID control $ROOT/eval/control
    uv run --no-sync python devtools/experiments.py collect $ID control $ROOT/control/fp32/full --into train
    ```

1. **Upload the checkpoints to Azure.**
    `checkpoint_return.py upload` sends the final checkpoint of each run (plus the steps and optimizer state the spec's `return_checkpoints` asks for) to `data/yiming/small-vlm/runs/<runner>/<id>/<arm>/`, one file at a time, checks each blob's size and sha256 after upload, and records the blob paths and hashes in `experiments/$ID/results/<arm>/checkpoints.json`.
    Run it on a login or transfer node with good outbound bandwidth (about 3 GB per Stage-2 checkpoint without optimizer state); rerunning it after an interruption skips the files already verified.

    ```bash
    export ID ROOT
    REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
      uv run --no-sync python devtools/checkpoint_return.py upload $ID control $ROOT/control/fp32/full'
    ```

1. **Upload offline W&B runs** (only with `VLM_WANDB_MODE=offline`): `uv run --no-sync python devtools/experiments.py wandb $ID` uploads them from the login node and records each arm's run URL in the spec; add `--metric train/loss` to export the loss curve into `figures/`.

1. **Write the Results.**
    Lead the spec's Results section with the answer to the question, then one table, then caveats, linking the files under `results/` that each number comes from; fill the one-line `result:`.
    Say where the numbers came from ([Comparing across clusters](#comparing-across-clusters)).

1. **Push and ask for review.**

    ```bash
    uv run --no-sync python devtools/experiments.py check            # the spec, caps and registry table
    git add experiments && git commit -m "experiments: $ID results" && git push
    gh pr edit "$PR" --remove-label exp:running --add-label exp:results
    gh pr comment "$PR" --body "🤖 <agent name> (runner <name>)
    results: <the result line>; please review the Results section"
    ```

The captain reviews on the PR and merges it; firstmate's `sync` then marks the spec `done` on `main` and moves the issue to Done, so no final push is needed, and you remove the launch worktree (`git worktree remove ../launch-$ID`).
Keep the run directories until the captain confirms the returned checkpoints arrived.

## Working the queue

With a standing instruction to work the queue, your work is every open PR labeled `experiment` whose spec names your runner, and `experiments.py queue` lists them, oldest first, from the clone on `main` (it fetches the `exp/*` branches and reads the PRs with `gh`):

```bash
cd <the clone from step 2> && git pull --ff-only
uv run --no-sync python devtools/experiments.py queue --runner $VLM_RUNNER
```

| State     | What is true                                                                   | What you do                                                     |
| --------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------- |
| `ready`   | the PR carries `exp:approved` and nothing has been submitted                   | launch it: steps 2, 3, 11 and 12 (with step 10 first if needed) |
| `smoke`   | proposed, and you have not commented on the PR yet                             | steps 2, 3, 5 (bring your profile) and 10                       |
| `running` | its jobs are submitted (`status: running`, `exp:running`, or `jobs:` filled)   | step 12: monitor, resume, and return the results                |
| `results` | its Results are pushed                                                         | nothing until the captain reviews; answer comments on the PR    |
| `waiting` | proposed or approval withdrawn, with your comment on it, and no `exp:approved` | nothing: never launch it                                        |

Set up once (steps 1 and 4-9, on the first PR), then repeat every 10-30 minutes:

1. **Take the next PR.**
    `queue --next` prints the oldest `ready` PR, else the oldest `smoke` one, as `<state> <URL>`, and exits 1 when neither exists.
    Work it per the runbook from step 2, then go back to the queue rather than waiting on it; a PR the queue does not show as `ready` is never launched, whatever its spec says.
1. **Look after the ones in flight.**
    Monitor every `running` PR (step 12) and write up each one whose jobs have finished.
1. **Answer the captain.**
    Read new comments on your open PRs (`gh pr view <URL> --comments`) and answer on the PR.

Several experiments may run at once when your GPUs allow, but each keeps its own slice shape: a training job gets exactly the GPUs on one node its spec and launcher name (4 for every current Stage-2 launcher), never fewer to fit beside another, and each experiment keeps its own worktree, launch checkout and `$VLM_RUNS_ROOT/<id>` output root.
Submitting more jobs than fit is fine, since Slurm queues them; changing a job's shape to start it sooner is not.
Until your cluster profile is on `main` (it lands when the first PR that carries it merges), bring it onto each new experiment branch as step 5 says.

## How firstmate sees your work

Firstmate runs `git fetch --all` and then `experiments.py sync` on Tillicum every few minutes while it is supervising, on a clone of `origin/main` that reads every unmerged `exp/*` branch.
That is how your pushed spec reaches the Linear issue (its status, jobs, result line and a link to the Results) and how the captain's approval in Linear reaches your PR as `exp:approved`, so expect either to take a few minutes, longer when firstmate is not running.
It reads only what you push: a spec change that stays on your cluster is invisible.
On Tillicum, `checkpoint_return.py fetch <id>` pulls your returned checkpoints back from the records you committed, checking every file's sha256.

## Rules

- **Never take someone else's experiment.**
    Work only on specs whose runner is you; claim an unassigned one (runner empty or `tillicum`) only when the captain tells you to in a comment on its PR, then set `runner:` to your name, quote the comment in the Log, and push.
- **Never approve.**
    Only the captain adds `exp:approved`, directly or through firstmate.
- **Never push to `main`**, and never use the captain's GitHub, Linear or other credentials.
- **Proposing your own experiment**: `uv run --no-sync python devtools/experiments.py new <slug>` creates a spec with `runner:` from `VLM_RUNNER`, and `experiments.py render` adds it to the registry table that `check` compares; push branch `exp/<id>`, open the PR with `gh pr create --template experiment.md --label experiment --label exp:proposed`, put its URL in `pr:`, and continue at step 10.

## Comparing across clusters

Every result says where it came from: the spec's `cluster:` names your profile, its Run section names the venv (torch, CUDA and transformers versions), the GPU model and count and anything else your profile page lists as different from Tillicum, and the launchers write `env-torch-<job>.txt` (commit, environment, `cluster=<name> host=<host> gpus=<model>`) into each run and evaluation directory, which `collect` brings into `results/`.
CAPEval scores depend on the judge model and deployment, which the judge records in `judge/pass-<k>/judge_metadata.json`.

Results from different clusters or hardware are not comparable by default: GPU kernels, precision support, GPU counts and library versions all move the numbers.
Never put runs from different clusters into one comparison without a matched anchor run, meaning one arm (usually the baseline) rerun on your cluster at the same commit and config whose numbers you compare with the Tillicum run first.
Before the first such comparison, validate the cluster with [clusters/validation.md](clusters/validation.md): its facts against the plan's assumptions, a 300-step replay of the fp32 control against Tillicum's recorded runs, and its data sources.
Without an anchor, compare arms only within your own cluster, and say so in the Results.

## Secrets

The keys your jobs need come from 1Password, read with the runner token: the launchers resolve the references in `devtools/runner-secrets.env` through `vlm_load_secrets` ([running-experiments.md](running-experiments.md#secrets)), and login-node tools read them in-process.
Nobody hands you keys one by one.

| Secret                                                                                                                         | Needed for                                                                                                                 |
| ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `WANDB_API_KEY`                                                                                                                | logging your training runs to W&B project `small-vlm`, as the team service account `small-vlm-runner`                      |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_DEPLOYMENT`, `CAPARENA_JUDGE_MODEL` | the CAPEval judge (`eval_capeval_judge.slurm`)                                                                             |
| `AZURE_SAS_TOKEN`                                                                                                              | streaming or downloading the training data, `fetch_azure_assets.py`, and uploading checkpoints with `checkpoint_return.py` |

Your runs log to the same W&B project as the captain's, grouped by experiment id, so `wandb.runs` in your spec links them like any other ([experiment-workflow.md](experiment-workflow.md#weights-and-biases)).
Without a 1Password token, the launchers fall back to a git-ignored `.env` next to your checkout, holding credentials issued to you for this work, never the captain's.
