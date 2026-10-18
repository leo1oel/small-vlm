"""Write an arm's step-0 model (checkpoint-0) exactly as its training run would, then stop.

It runs the arm's normal training entry (config, overrides, model build, `model.init_state`
such as a PORTAL initialization, the energon stream) with trainer.milestone_save_steps
containing 0, so train() saves the evaluation-only initialization snapshot
`<output_dir>/checkpoint-0`, and then stops where the optimizer would take its first step.
The PT1/PT2 step-0 tests score that snapshot with read_shock_score.py.

  devtools/submit.sh eval devtools/campaign_step0.slurm <arm> --size 0.6b --seed 42 \\
      -- trainer.output_dir=<dir> [model.init_state=<portal safetensors>]
"""

from __future__ import annotations

import sys
from pathlib import Path


class Step0Saved(Exception):
    """Raised in place of the first optimizer step."""


def output_dir(argv: list[str]) -> Path:
    for item in reversed(argv):
        if item.startswith("trainer.output_dir="):
            return Path(item.split("=", 1)[1])
    raise SystemExit("pass trainer.output_dir=<dir>")


def main() -> None:
    from run_vlm_with_sdpa_backend import configure_sdpa_backends

    configure_sdpa_backends()
    from vlm.train.vlm_trainer import VLMTrainer

    reached = []

    def stop(self, *args, **kwargs):
        reached.append(True)
        raise Step0Saved

    VLMTrainer.train = stop  # type: ignore[method-assign]
    import vlm.vlm as entry

    target = output_dir(sys.argv[1:]) / "checkpoint-0"
    if target.exists():
        # train() would resume from it and write nothing.
        raise SystemExit(f"{target} exists; use a fresh trainer.output_dir")
    try:
        entry.main_cli()
    except (Step0Saved, SystemExit):
        # Hydra reports the task's exception and exits 1; only the planned stop is fine.
        if not reached:
            raise
    if not (target / "model.safetensors").exists() and not list(target.glob("*.safetensors")):
        raise SystemExit(f"no step-0 snapshot at {target}: is 0 in trainer.milestone_save_steps?")
    print(f"step-0 snapshot written: {target}", flush=True)


if __name__ == "__main__":
    main()
