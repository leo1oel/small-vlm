# Running experiments on Tillicum

This is the practical guide for an agent (or person) who has an approved experiment spec (its Linear issue is in Approved) and needs to run it.
The approval and record-keeping side is in [experiment-workflow.md](experiment-workflow.md); this note covers the cluster.

## Ground rules on the login node

- The login node caps memory at 16 GB for all of the user's processes together, and several agents share it.
    Keep login-node Python under about 2 GB: editing, git, `devtools/experiments.py`, and single light test files are fine; loading a model, GPU work, or the full test suite go to Slurm.
- The home directory is nearly out of quota.
    Keep caches and scratch on `/gpfs/scrubbed/jiawei/`: `UV_CACHE_DIR=/gpfs/scrubbed/jiawei/uv-cache` and `HF_HOME=/gpfs/scrubbed/jiawei/hf` are the conventions, and set `TMPDIR`, `npm_config_cache` and `MSC_CACHE_DIR` there too before anything that downloads, plus `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` for runs with the compiled throughput flags.
- Never modify the main checkout `/gpfs/projects/krishna/jiaweigu/small-vlm` or any shared venv from a task; work in your own worktree.

## Environment

| What                      | Where                                                                                                                          |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Shared venv (current)     | `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214`: torch 2.14.1, transformers 5.19.0, built from `uv.lock`                          |
| Previous venv (read-only) | `/gpfs/scrubbed/jiawei/venvs/small-vlm-orb`: torch 2.12.0, transformers 5.10.1, only to extend a campaign begun on it          |
| Modules                   | `module load gcc/13.4.0 cuda/13.0.0`; DeepSpeed's import probes `nvcc` even with `trainer.deepspeed=null`, so GPU jobs need it |
| Slurm account and QOS     | `--account=video --qos=normal`                                                                                                 |
| Training partition        | `gpu-h200`, typically `--gpus=h200:4 --cpus-per-task=32 --mem=500G`                                                            |
| Small jobs                | `gpu-h200-mig`, one 18 GB slice: `--gres=gpu:1 --cpus-per-task=1 --mem=30G`                                                    |
| Run outputs               | `/gpfs/scrubbed/jiawei/vision-distill-stage1/<campaign>/`                                                                      |
| Hugging Face cache        | `/gpfs/scrubbed/jiawei/hf`, used offline (`HF_HUB_OFFLINE=1`)                                                                  |
| CAPEval data              | `/gpfs/scrubbed/jiawei/benchmarks/CAPEval`                                                                                     |
| Linear API key            | `$LINEAR_API_KEY` or `~/.config/linear/api_key`, read by `devtools/experiments.py`; never commit or print it                   |

A worktree's `.venv` is a symlink to the shared venv, whose editable `vlm` install points at the main checkout.
So set `PYTHONPATH=$PWD/src:$PWD/devtools` (the launchers do this from `REPO`) to run your own code, and never `uv sync` in a worktree, because that re-points the shared venv for every other worktree.
Run tools with `uv run --no-sync`, for example `uv run --no-sync python devtools/experiments.py list`.

Use a MIG slice for evaluation, inference, debugging and tests, and full `gpu-h200` GPUs for training and multi-GPU work.
A slice has about 18 GB of GPU memory and 30 GB of host RAM is a safe request; when moving an existing script to MIG, change its whole resource request (partition, `--gres`, CPUs, memory), not just the partition, and keep prompts, decoding and sample sets unchanged.
MIG timings are not comparable with full-GPU timings, so benchmark compared arms on the same resource shape.

## Launching

1. **Check out the approved commit.**
    Once the Linear issue is in Approved (or the PR has `exp:approved`), `uv run --no-sync python devtools/experiments.py sync` on the experiment branch records the approved PR head as `commit:`; commit and push that.
    Run from a worktree whose `git rev-parse HEAD` equals the spec's `commit` and whose `git status --porcelain` is empty.
    Leave that checkout untouched until every job, including resubmissions, has started, since jobs import code when they start.

1. **Pick the launcher.**
    `devtools/README.md` lists the launchers for the current experiments; `grep -l <config> devtools/*.slurm` finds the one for a config.
    Most launchers take `REPO` from the environment (default: the main checkout) and fix their output root and `#SBATCH --output` path.
    The precision-control and caption-direct launchers instead require the campaign root (`PRECISION_CONTROL_ROOT`, `DIRECT_CAPTION_ROOT`), and the external-encoder launcher defaults to a fresh per-job directory, because their old fixed roots hold finished runs.
    A new campaign usually copies the closest launcher to a new `devtools/<name>.slurm` with its own `ROOT` and output path, committed on the experiment branch before approval.

1. **Smoke it before approval.**
    Launchers with a `smoke` or `resume-check` mode run four optimizer steps with the full schedule horizon (`VLM_SEGMENT_STEPS`); put the job id and a few log lines in the spec and the PR's Evidence.
    A misspelled override fails at Hydra compose time, because every key is checked against `src/vlm/config/config_schema.py`.

1. **Submit from the worktree root.**

    ```bash
    REPO=$PWD sbatch --job-name=<id>-<arm> devtools/<launcher>.slurm <args>
    ```

    Then add each job to the spec's `jobs:` list, run `uv run --no-sync python devtools/experiments.py sync`, commit, push, and swap the PR label to `exp:running`.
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

- **CAPEval and COCO-1000:** `sbatch devtools/eval_precision_control.slurm <checkpoint> <out_dir>` runs the COCO-1000 held-out scorer and then CAPEval captions (MATH SDPA, greedy, `--max-new-tokens 1024`) on a MIG slice, and writes checkpoint hashes and environment provenance into `<out_dir>`.
- **CAPEval judging:** `CAPTIONS=<out_dir>/capeval-captions.json MODEL_NAME=<name> OUTPUT_DIR=<out_dir>/judge sbatch devtools/eval_capeval_judge.slurm`.
    The judge reads Azure credentials from the main checkout's `.env`, so leave `REPO` unset for it; it only calls the API, and past runs moved it to a MIG slice by overriding the resources on the `sbatch` line.
- A single judge pass moves CAPEval C and P by about 1-2 points on identical captions, so plan repeated judge passes when the expected effect is that small.
    When more than about 5% of captions hit the token cap, evaluate at 2048 tokens.
- `devtools/paper_heldout_score.py` asserts that its forward matches the full model forward; it failed on caption-direct checkpoints until `f16f29b` gave the scorer the 2D image RoPE, and it passes on them since (audit 3 re-verified it on the direct-CE checkpoint).
- Other probes and benchmark harnesses are indexed in `devtools/README.md` and [evaluation-harnesses.md](evaluation-harnesses.md).

## Provenance

Every run directory should let someone reproduce it without asking.
The key launchers call `write_provenance <dir>` from `devtools/launcher_provenance.sh`, which writes `commit=<sha> dirty=<n>`, the Python environment, and torch/CUDA/cuDNN/NCCL versions to `env-torch-<job>.txt` and a `uv pip freeze` to `env-freeze-<job>.txt`; the precision launcher adds `source-sha256-<job>.txt` for the training sources, and the evaluation launcher adds `checkpoint-sha256.txt`.
A new launcher should source the same helper and call it on its run directory.
Hydra writes the fully composed config to `<run>/hydra/.hydra/config.yaml`, and the spec records the commit, launcher command and job ids, which together pin the run.

## Tests and lint

- Run tests as `PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python -m pytest -p no:cacheprovider tests/<file>.py`.
    On the current venv the full suite passes with pytest's default assertion rewriting; on older environments, collection could fail with `@jit functions should be defined in a Python file` from triton, and `--assert=plain` works around that.
- Run one light test file on the login node at most; run the full suite in a MIG job, where it takes about a minute.
    Set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` so collection does not reach the network.
- `uv run --no-sync python devtools/lint.py` is the CI lint gate: codespell and ruff (both rewrite files in place), then `basedpyright --level error`.
    Fix a new basedpyright diagnostic that fails CI by disabling its rule in `[tool.basedpyright]` in `pyproject.toml`, next to the existing baseline, rather than relaxing `--level`.
