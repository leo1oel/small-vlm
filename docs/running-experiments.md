# Running experiments

This is the practical guide for an agent (or person) who has an approved experiment spec (its Linear issue is in Approved, or its PR carries `exp:approved`) and needs to run it.
The approval and record-keeping side is in [experiment-workflow.md](experiment-workflow.md); this note covers the cluster.
Run only experiments whose runner is you (see [experiment-workflow.md](experiment-workflow.md#runners)); an agent on a cluster other than Tillicum follows the runbook in [onboarding-external-agent.md](onboarding-external-agent.md), which this page backs with detail.

## Cluster profiles

Each cluster that runs experiments has a profile: [clusters/tillicum.md](clusters/tillicum.md) is the captain's cluster and the default, and [clusters/TEMPLATE.md](clusters/TEMPLATE.md) lists what a new one must define.
Read your cluster's page first: it holds the login-node and quota rules, the venv, the Slurm account and partitions, and the GPU notes this guide assumes.
[clusters/data.md](clusters/data.md) lists the datasets, checkpoints and caches a run reads, with their Tillicum paths and sizes.

The launchers source `devtools/cluster_env.sh` right after `REPO` is set, which loads `devtools/clusters/$VLM_CLUSTER.sh` (default `tillicum`) and exports the cluster's paths (`VLM_HF_HOME`, `VLM_RUNS_ROOT`, `VLM_DATASETS`, `VLM_CHECKPOINTS`, `VLM_BENCHMARKS`, `VLM_VENV`, ...), and `vlm_load_modules` loads its CUDA modules.
Any of those values can be overridden by exporting it before submitting, since `sbatch` passes the environment to the job.
The current launchers' `#SBATCH` lines (every launcher a spec names, and those [clusters/data.md](clusters/data.md#launchers-that-still-hard-code-tillicum) lists as converted) hold only cluster-neutral resources (GPU count, CPUs, memory, time); the account, partition, QoS, GPU type and log path come from the profile's `VLM_SBATCH_TRAIN`, `VLM_SBATCH_EVAL` and `VLM_SBATCH_API` through `devtools/submit.sh <train|eval|api> [sbatch options] devtools/<launcher>.slurm [args]`, which also writes the log to `$VLM_RUNS_ROOT/logs/<job name>-<job id>.out` (or under `$VLM_LOG_DIR`) and creates that directory.
Options after the shape win over the profile's, for example `--qos=debug --time=00:30:00` for a smoke, and `--test-only` validates a request without queueing it.
Older launchers still hard-code some Tillicum paths; [clusters/data.md](clusters/data.md#launchers-that-still-hard-code-tillicum) says which and how to override them.

## Launching

1. **Check out the approved commit.**
    Once the Linear issue is in Approved (or the PR has `exp:approved`), `uv run --no-sync python devtools/experiments.py sync` on the experiment branch records the approved PR head as `commit:`; commit and push that.
    Run from a worktree whose `git rev-parse HEAD` equals the spec's `commit` and whose `git status --porcelain` is empty.
    Check that the spec's runner is you: `sync` warns and leaves the spec alone when the issue's `runner:` label names another agent.
    Leave that checkout untouched until every job, including resubmissions, has started, since jobs import code when they start.

1. **Pick the launcher.**
    `devtools/README.md` lists the launchers for the current experiments; `grep -l <config> devtools/*.slurm` finds the one for a config.
    The current launchers take `REPO` from the environment (`submit.sh` sets it to its own checkout, else the submit directory).
    The precision-control, caption-direct and read-shock launchers require the campaign root (`PRECISION_CONTROL_ROOT`, `DIRECT_CAPTION_ROOT`, `READ_SHOCK_ROOT`), and the external-encoder launcher defaults to a fresh per-job directory, because their old fixed roots hold finished runs.
    A new campaign usually copies the closest launcher to a new `devtools/<name>.slurm` with its own root under `$VLM_RUNS_ROOT`, committed on the experiment branch before approval; keep it free of cluster paths and cluster `#SBATCH` options, which `tests/test_launcher_contracts.py` checks for every launcher a spec names.

1. **Smoke it before approval.**
    Launchers with a `smoke` or `resume-check` mode run four optimizer steps with the full schedule horizon (`VLM_SEGMENT_STEPS`); put the job id and a few log lines in the spec and the PR's Evidence.
    A misspelled override fails at Hydra compose time, because every key is checked against `src/vlm/config/config_schema.py`.

1. **Submit from the worktree root.**

    ```bash
    VLM_EXPERIMENT=<id> VLM_ARM=<arm> devtools/submit.sh train --job-name=<id>-<arm> devtools/<launcher>.slurm <args>
    ```

    `VLM_EXPERIMENT` and `VLM_ARM` name the W&B run `<id>/<arm>` in group `<id>` ([Weights and Biases](#weights-and-biases)); use the arm names of the spec's Design table and `jobs:` list.
    `--parsable` makes `sbatch` print only the job id, so `TRAIN=$(... submit.sh train --parsable ...)` and `--dependency=afterok:$TRAIN` chain the evaluation after the training job ([the runbook](onboarding-external-agent.md#11-wait-for-approval-then-launch) has the three Stage-2 jobs).

    On another cluster, `VLM_RUNNER` and `VLM_CLUSTER` must be exported in the submitting shell (the jobs inherit them).
    The Stage-2 training launchers run `torchrun --nproc_per_node=4`, and the effective batch is part of the experiment, so request exactly 4 GPUs and do not edit the count.
    Then add each job to the spec's `jobs:` list and set `cluster:` to the profile name, run `uv run --no-sync python devtools/experiments.py sync`, commit, push, and swap the PR label to `exp:running`.
    `sync` moves the Linear issue to Running and posts the job ids there; run it from the experiment branch's worktree, not the frozen launch checkout, which must stay at `commit`.

## Monitoring

- `uv run --no-sync python devtools/experiments.py list` shows every experiment with live job states and Linear issue states, and warns about jobs that ended without completing.
- When `sync` moves a spec to `results`, it also moves the Linear issue to In Review; after evaluating, fill `result:` and the Results section and run `sync` again so the issue gets the one-line result and a link to it.
- `squeue --me` and `sacct -X -j <ids> --format=JobID,JobName,State,Elapsed,End` give the raw Slurm view.
- Logs go to `$VLM_LOG_DIR/<job name>-<job id>.out` (default `$VLM_RUNS_ROOT/logs`); the progress bar uses carriage returns, so read one with `tail -c 2000 <log> | tr '\r' '\n'`.
- Each checkpoint's `trainer_state.json` holds the logged history, and the run's W&B page shows it live on a cluster that logs online ([Weights and Biases](#weights-and-biases)).

## Resuming

Training resumes automatically from the newest complete checkpoint in `trainer.output_dir` that has optimizer and scheduler state, so resubmit the same launcher with the same arguments from the same commit checkout and do not change `trainer.output_dir`.
A checkpoint is complete once rank 0 has written `checkpoint_complete.json` after every rank's save callbacks; a save cut off before that (for example by a preemption) is skipped with a warning, and checkpoints from before the marker existed need `trainer_state.json` and, for energon runs, rank 0's loader state.
Launchers that source `devtools/run_dir_guard.sh` refuse a directory that already holds checkpoints unless `RESUME=1` is set (a Slurm requeue is allowed), and refuse one whose newest checkpoint reached `max_steps`; resuming a finished run is a no-op in `train()`.
Model-only snapshots have no optimizer state; auto-resume skips them for an older full checkpoint and only falls back to a weights-only resume under plain DDP when none exists.
Milestone checkpoints (`trainer.milestone_save_steps`) survive `save_total_limit` rotation, so list every step you will evaluate there.
When a job is resubmitted, replace its id in `jobs:` and note the failed id and cause in the spec's Log.

## Evaluating

- **The campaign suite:** `devtools/eval_tier_a.sh <checkpoint> <out_dir> --name <id>-<arm>` submits every tier-A measurement of one checkpoint (CAPEval at 2048 tokens with three judge passes, COCO-1000, ReCap-256, the likelihood benchmarks, geometry and probes) and its summary `tier_a.json`; tier B (the SFT probe and lmms-eval benchmarks) and the statistics are in [evaluation-harnesses.md](evaluation-harnesses.md#the-campaign-suite).
- **CAPEval and COCO-1000:** `devtools/submit.sh eval devtools/eval_precision_control.slurm <checkpoint> <out_dir>` runs the COCO-1000 held-out scorer and then CAPEval captions (MATH SDPA, greedy, `MAX_NEW_TOKENS`, default 1024) on one GPU (a MIG slice on Tillicum), and writes checkpoint hashes and environment provenance into `<out_dir>`; `LIMIT=<n>` scores only the first n images of each, for a smoke.
- **CAPEval judging:** `CAPTIONS=<out_dir>/capeval-captions.json MODEL_NAME=<name> OUTPUT_DIR=<out_dir>/judge devtools/submit.sh api devtools/eval_capeval_judge.slurm` runs `PASSES` (default 3) judge passes into `<out_dir>/judge/pass-<k>/`.
    The judge loads the Azure credentials with `vlm_load_secrets` ([Secrets](#secrets)) and stops when one is missing; it only calls the API, so the `api` shape asks for no GPU (on Tillicum the default partition takes it and bills no GPU hours).
- **Returning results:** the evaluation outputs go into the spec's `results/<arm>/` with `experiments.py collect`, and checkpoints to Azure with `devtools/checkpoint_return.py` ([experiment-workflow.md](experiment-workflow.md#results-and-figures)).
- A single judge pass moves CAPEval C and P by about 1-2 points on identical captions, which is why the judge runs three passes by default and `devtools/eval_stats.py` folds the pass-to-pass spread into its intervals.
    When more than about 5% of captions hit the token cap, evaluate at 2048 tokens.
- `devtools/paper_heldout_score.py` asserts that its forward matches the full model forward; it failed on caption-direct checkpoints until `f16f29b` gave the scorer the 2D image RoPE, and it passes on them since (audit 3 re-verified it on the direct-CE checkpoint).
- Other probes and benchmark harnesses are indexed in `devtools/README.md` and [evaluation-harnesses.md](evaluation-harnesses.md).

## Secrets

API keys live in 1Password, so no agent is handed them one by one.
Vault `small-vlm-runners` holds what jobs need, each as a PASSWORD item titled by its variable name: `WANDB_API_KEY`, the Azure judge settings (`AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION`, `CAPARENA_JUDGE_PROVIDER`, `CAPARENA_JUDGE_MODEL`, `CAPARENA_CONTENT_POLICY_HANDLING`) and `AZURE_SAS_TOKEN`; the Linear key is not in it.
Its `WANDB_API_KEY` belongs to W&B service account `small-vlm-runner` in team `leonardo666-tsinghua-university`, not to a person, so it can write to every project in that team and runs it logs show no human user.
`devtools/runner-secrets.env` lists them as secret references (`op://small-vlm-runners/<NAME>/password`), never values.
Runners read the vault with a read-only 1Password service-account token issued by the captain ([onboarding-external-agent.md](onboarding-external-agent.md#secrets)).

1. **Install the token and the CLI.**
    Put the token in `~/.config/op/runners-token` (mode 600; `VLM_OP_TOKEN_FILE` names another file) or export it as `OP_SERVICE_ACCOUNT_TOKEN`, and install the 1Password CLI `op` (2.41.0, e.g. at `~/.local/bin/op`, or name it with `VLM_OP`).
    Never commit the token, paste it into a spec, PR or comment, or pass it on a command line.
1. **Let the launchers load it.**
    `devtools/cluster_env.sh` defines `vlm_load_secrets [REQUIRED_VAR...]` (from `devtools/secrets.sh`), which every launcher that needs a key calls, and every training launcher calls directly or through `vlm_wandb_env`, whatever the W&B mode, so a streaming run gets `AZURE_SAS_TOKEN`.
    It runs `op run --env-file devtools/runner-secrets.env` (`VLM_OP_ENV_FILE` names another template) with the token in `op`'s environment and exports each secret the job's environment leaves unset, so a value exported before `sbatch` wins; values pass only through a pipe, never to disk, logs, provenance files or a command line, and its messages name keys only.
    With a token but no `op`, or when `op` fails (a revoked token, a missing item), it fails the job and says why, rather than running without keys.
    Without a token it sources `$VLM_ENV_FILE` (default `$REPO/.env`), for a runner whose keys were issued to it directly.

For a one-off command, `OP_SERVICE_ACCOUNT_TOKEN="$(<~/.config/op/runners-token)" op run --env-file devtools/runner-secrets.env -- <command>` injects the same secrets into one process.
Login-node tools read them in-process through `devtools/op_secrets.py` (`op read`); `experiments.py wandb` and `sync` use it for `WANDB_API_KEY`.

## Weights and Biases

Every training run logs to project `small-vlm` under entity `leonardo666-tsinghua-university`, grouped by experiment id and named `<id>/<arm>` ([experiment-workflow.md](experiment-workflow.md#weights-and-biases)).
The training launchers call `vlm_wandb_env <wandb_dir> <arm> [group]` from `devtools/wandb_env.sh`, which sets the entity, project, group, name and tags from `VLM_EXPERIMENT`, `VLM_ARM`, the cluster and the runner, keeps W&B's caches under `VLM_SCRATCH`, and exports `WANDB_NAME`, which the launcher passes as `trainer.run_name`; the trainer adds the experiment, arm, cluster, runner, commit and Slurm job to the run config under `vlm/`.
Without `VLM_EXPERIMENT`, a launcher names and groups its runs as it did before.

Whether a run logs online depends on the compute nodes' network, which `devtools/submit.sh eval devtools/check_egress.slurm` measures (and with the `train` shape when training runs on other nodes); its `wandb-egress:` line says `reachable` or `unreachable`, and the lines after it do the same for the Azure blob and Azure OpenAI.
Record the answer as `VLM_WANDB_MODE` in the cluster profile: `online` when reachable (Tillicum), else `offline`.
An online run's id is fixed by its run directory and name, so a resumed or requeued job continues the same run.
It needs `WANDB_API_KEY`; without one, `vlm_wandb_env` warns and logs offline instead.
Offline runs land in `WANDB_DIR` (the run directory) and, once their job has stopped writing them for 10 minutes, are uploaded from the login node by `uv run --no-sync python devtools/experiments.py wandb <id>`, which also names, groups and tags them and records each arm's URL in the spec's `wandb.runs`; `experiments.py sync` does this for your running and results specs, and `--no-wandb` skips it.
Uploads are skipped for runs W&B already has, so both are safe to repeat.

## Provenance

Every run directory should let someone reproduce it without asking.
The key launchers call `write_provenance <dir>` from `devtools/launcher_provenance.sh`, which writes `commit=<sha> dirty=<n>`, the Python environment, torch/CUDA/cuDNN/NCCL versions and `cluster=<profile> host=<host> gpus=<count x model>` to `env-torch-<job>.txt` and a `uv pip freeze` to `env-freeze-<job>.txt`; the precision launcher adds `source-sha256-<job>.txt` for the training sources, and the evaluation launcher adds `checkpoint-sha256.txt`.
A new launcher should source the same helper and call it on its run directory.
Hydra writes the fully composed config to `<run>/hydra/.hydra/config.yaml`, and the spec records the commit, cluster, launcher command and job ids, which together pin the run.
Results from different clusters or hardware go into one comparison only through a matched anchor run (see [experiment-workflow.md](experiment-workflow.md#results-and-figures)).

## Tests and lint

- Run tests as `PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python -m pytest -p no:cacheprovider tests/<file>.py`.
    On the current venv the full suite passes with pytest's default assertion rewriting; on older environments, collection could fail with `@jit functions should be defined in a Python file` from triton, and `--assert=plain` works around that.
- Keep login-node Python light and run the full suite on a GPU node (on Tillicum a MIG job, where it takes about a minute; [clusters/tillicum.md](clusters/tillicum.md)).
    Set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` so collection does not reach the network.
- `uv run --no-sync python devtools/lint.py` is the CI lint gate: codespell and ruff (both rewrite files in place), then `basedpyright --level error`.
    Fix a new basedpyright diagnostic that fails CI by disabling its rule in `[tool.basedpyright]` in `pyproject.toml`, next to the existing baseline, rather than relaxing `--level`.
