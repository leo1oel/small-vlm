# Running experiments

This is the practical guide for an agent (or person) who has an approved experiment spec (its Linear issue is in Approved, or its PR carries `exp:approved`) and needs to run it.
The approval and record-keeping side is in [experiment-workflow.md](experiment-workflow.md); this note covers the cluster.
Run only experiments whose runner is you (see [experiment-workflow.md](experiment-workflow.md#runners)); an agent on a cluster other than Tillicum starts with [onboarding-external-agent.md](onboarding-external-agent.md).

## Cluster profiles

Each cluster that runs experiments has a profile: [clusters/tillicum.md](clusters/tillicum.md) is the captain's cluster and the default, and [clusters/TEMPLATE.md](clusters/TEMPLATE.md) lists what a new one must define.
Read your cluster's page first: it holds the login-node and quota rules, the venv, the Slurm account and partitions, and the GPU notes this guide assumes.
[clusters/data.md](clusters/data.md) lists the datasets, checkpoints and caches a run reads, with their Tillicum paths and sizes.

The launchers source `devtools/cluster_env.sh` right after `REPO` is set, which loads `devtools/clusters/$VLM_CLUSTER.sh` (default `tillicum`) and exports the cluster's paths (`VLM_HF_HOME`, `VLM_RUNS_ROOT`, `VLM_DATASETS`, `VLM_CHECKPOINTS`, `VLM_BENCHMARKS`, `VLM_VENV`, ...), and `vlm_load_modules` loads its CUDA modules.
Any of those values can be overridden by exporting it before `sbatch`, since `sbatch` passes the environment to the job.
The Slurm settings live in each launcher's `#SBATCH` lines, which carry Tillicum's account, partitions and log paths; on another cluster, override them with `SBATCH_ACCOUNT`, `SBATCH_QOS` and `SBATCH_PARTITION` in the environment or with `sbatch` options (`--account`, `--partition`, `--gpus`, `--output`), which win over both.
Older launchers still hard-code some Tillicum paths; [clusters/data.md](clusters/data.md#launchers-that-still-hard-code-tillicum) says which and how to override them.

## Launching

1. **Check out the approved commit.**
    Once the Linear issue is in Approved (or the PR has `exp:approved`), `uv run --no-sync python devtools/experiments.py sync` on the experiment branch records the approved PR head as `commit:`; commit and push that.
    Run from a worktree whose `git rev-parse HEAD` equals the spec's `commit` and whose `git status --porcelain` is empty.
    Check that the spec's runner is you: `sync` warns and leaves the spec alone when the issue's `runner:` label names another agent.
    Leave that checkout untouched until every job, including resubmissions, has started, since jobs import code when they start.

1. **Pick the launcher.**
    `devtools/README.md` lists the launchers for the current experiments; `grep -l <config> devtools/*.slurm` finds the one for a config.
    Most launchers take `REPO` from the environment (default: the main checkout) and fix their output root and `#SBATCH --output` path.
    The precision-control and caption-direct launchers instead require the campaign root (`PRECISION_CONTROL_ROOT`, `DIRECT_CAPTION_ROOT`), and the external-encoder launcher defaults to a fresh per-job directory, because their old fixed roots hold finished runs.
    A new campaign usually copies the closest launcher to a new `devtools/<name>.slurm` with its own `ROOT` under `$VLM_RUNS_ROOT` and output path, committed on the experiment branch before approval.

1. **Smoke it before approval.**
    Launchers with a `smoke` or `resume-check` mode run four optimizer steps with the full schedule horizon (`VLM_SEGMENT_STEPS`); put the job id and a few log lines in the spec and the PR's Evidence.
    A misspelled override fails at Hydra compose time, because every key is checked against `src/vlm/config/config_schema.py`.

1. **Submit from the worktree root.**

    ```bash
    REPO=$PWD sbatch --job-name=<id>-<arm> devtools/<launcher>.slurm <args>
    ```

    On another cluster, set `VLM_CLUSTER` and pass that cluster's Slurm options and a log path, for example `REPO=$PWD VLM_CLUSTER=delta sbatch --account=<acct> --partition=<gpu partition> --output=<log dir>/%j.out ...`.
    Then add each job to the spec's `jobs:` list and set `cluster:` to the profile name, run `uv run --no-sync python devtools/experiments.py sync`, commit, push, and swap the PR label to `exp:running`.
    `sync` moves the Linear issue to Running and posts the job ids there; run it from the experiment branch's worktree, not the frozen launch checkout, which must stay at `commit`.

## Monitoring

- `uv run --no-sync python devtools/experiments.py list` shows every experiment with live job states and Linear issue states, and warns about jobs that ended without completing.
- When `sync` moves a spec to `results`, it also moves the Linear issue to In Review; after evaluating, fill `result:` and the Results section and run `sync` again so the issue gets the one-line result and a link to it.
- `squeue --me` and `sacct -X -j <ids> --format=JobID,JobName,State,Elapsed,End` give the raw Slurm view.
- Training logs go to the launcher's `#SBATCH --output` path, usually `<output_root>/logs/<jobid>.out`; the progress bar uses carriage returns, so read it with `tail -c 2000 <log> | tr '\r' '\n'`.
- Each checkpoint's `trainer_state.json` holds the logged history, and Weights & Biases runs offline into `WANDB_DIR` (the run directory) for a later `wandb sync`.

## Resuming

Training resumes automatically from the newest complete checkpoint in `trainer.output_dir` that has optimizer and scheduler state, so resubmit the same launcher with the same arguments from the same commit checkout and do not change `trainer.output_dir`.
A checkpoint is complete once rank 0 has written `checkpoint_complete.json` after every rank's save callbacks; a save cut off before that (for example by a preemption) is skipped with a warning, and checkpoints from before the marker existed need `trainer_state.json` and, for energon runs, rank 0's loader state.
Launchers that source `devtools/run_dir_guard.sh` refuse a directory that already holds checkpoints unless `RESUME=1` is set (a Slurm requeue is allowed), and refuse one whose newest checkpoint reached `max_steps`; resuming a finished run is a no-op in `train()`.
Model-only snapshots have no optimizer state; auto-resume skips them for an older full checkpoint and only falls back to a weights-only resume under plain DDP when none exists.
Milestone checkpoints (`trainer.milestone_save_steps`) survive `save_total_limit` rotation, so list every step you will evaluate there.
When a job is resubmitted, replace its id in `jobs:` and note the failed id and cause in the spec's Log.

## Evaluating

- **CAPEval and COCO-1000:** `sbatch devtools/eval_precision_control.slurm <checkpoint> <out_dir>` runs the COCO-1000 held-out scorer and then CAPEval captions (MATH SDPA, greedy, `--max-new-tokens 1024`) on one GPU (a MIG slice on Tillicum), and writes checkpoint hashes and environment provenance into `<out_dir>`.
- **CAPEval judging:** `CAPTIONS=<out_dir>/capeval-captions.json MODEL_NAME=<name> OUTPUT_DIR=<out_dir>/judge sbatch devtools/eval_capeval_judge.slurm`.
    The judge reads Azure credentials from `$REPO/.env`, which on Tillicum is the main checkout's, so leave `REPO` unset for it there; it only calls the API, and past runs moved it to a MIG slice by overriding the resources on the `sbatch` line.
- A single judge pass moves CAPEval C and P by about 1-2 points on identical captions, so plan repeated judge passes when the expected effect is that small.
    When more than about 5% of captions hit the token cap, evaluate at 2048 tokens.
- `devtools/paper_heldout_score.py` asserts that its forward matches the full model forward; it failed on caption-direct checkpoints until `f16f29b` gave the scorer the 2D image RoPE, and it passes on them since (audit 3 re-verified it on the direct-CE checkpoint).
- Other probes and benchmark harnesses are indexed in `devtools/README.md` and [evaluation-harnesses.md](evaluation-harnesses.md).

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
