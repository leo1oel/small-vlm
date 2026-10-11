"""Record where a training run came from in its W&B config.

The launchers export the experiment id, arm, cluster, runner and commit
(devtools/wandb_env.sh); `RunMetadataCallback` copies them into the W&B run's config
under `vlm/`, next to the TrainingArguments and model config the HF WandbCallback logs,
so every run in the shared project can be traced to its spec, commit and cluster.
It only reads and logs metadata, so training is unchanged with or without W&B.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any

from transformers import TrainerCallback

# Config key -> environment variable the launcher sets.
ENVIRONMENT = {
    "experiment": "VLM_EXPERIMENT",
    "arm": "VLM_ARM",
    "cluster": "VLM_CLUSTER",
    "runner": "VLM_RUNNER",
    "git_commit": "VLM_GIT_COMMIT",
    "slurm_job_id": "SLURM_JOB_ID",
}
DEFAULT_RUNNER = "tillicum"


def run_metadata(environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """The `vlm/` config entries for this run; a runner left unset is the captain's agent."""
    meta = {key: environ.get(name, "").strip() for key, name in ENVIRONMENT.items()}
    meta["runner"] = meta["runner"] or DEFAULT_RUNNER
    return {f"vlm/{key}": value for key, value in meta.items() if value}


class RunMetadataCallback(TrainerCallback):
    """Adds `run_metadata()` to the active W&B run once training starts.

    It runs after the HF WandbCallback (callbacks fire in the order they were added),
    whose `on_train_begin` calls `wandb.init`; ranks without a run are skipped.
    """

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        wandb = sys.modules.get("wandb")
        if wandb is None or getattr(wandb, "run", None) is None:
            return
        wandb.run.config.update(run_metadata(), allow_val_change=True)
