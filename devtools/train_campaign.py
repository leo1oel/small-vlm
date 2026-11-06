"""Training entry of the campaign launcher (devtools/train_campaign.slurm).

It runs the normal `vlm` entry with three additions every campaign arm shares:

- each logged training step carries `step_time_s` and `peak_memory_allocated_gib`, which
  the 150-step throughput benchmark summarizes (`devtools/campaign.py bench-summary`);
- `precision-contract.json` in the run directory records how trainable tensors are
  stored: fp32 master weights under DDP (`prepare_trainable_parameter_precision`), or
  DeepSpeed ZeRO's fp32 master partitions for the sizes that shard; a resumed run must
  keep the contract it started with;
- cuDNN SDPA is disabled when VLM_DISABLE_CUDNN_SDPA=1, as on every Stage-2 launcher.

Arguments are those of `python -m vlm` (-cn <config> and Hydra overrides).
"""

import importlib
import json
import os
import time
from collections import Counter
from pathlib import Path

from run_vlm_with_sdpa_backend import configure_sdpa_backends


def trainable_elements_by_dtype(model) -> dict[str, int]:
    counts = Counter()
    for parameter in model.parameters():
        if parameter.requires_grad:
            counts[str(parameter.dtype)] += parameter.numel()
    return dict(counts)


def contract(model, training_args, promoted: int) -> dict:
    deepspeed = training_args.deepspeed
    stage = None
    if deepspeed:
        config = (
            deepspeed if isinstance(deepspeed, dict) else json.loads(Path(deepspeed).read_text())
        )
        stage = config.get("zero_optimization", {}).get("stage")
    return {
        "master_weights": f"deepspeed zero-{stage} fp32 partitions"
        if deepspeed
        else "fp32 parameters",
        "trainable_elements_by_dtype": trainable_elements_by_dtype(model),
        "promoted_elements": promoted,
        "compute": "bf16 autocast" if training_args.bf16 else "fp32",
    }


def check_existing_contract(path: Path, payload: dict) -> None:
    """A resumed run must keep the parameter storage it started with."""
    if not path.exists():
        return
    saved = json.loads(path.read_text())
    for key in ("master_weights", "trainable_elements_by_dtype"):
        if saved.get(key) != payload[key]:
            raise ValueError(
                f"refusing to change {key} in an existing run: {saved.get(key)} -> {payload[key]}"
            )


def install() -> None:
    train_module = importlib.import_module("vlm.train.train")
    prepare = train_module.prepare_trainable_parameter_precision

    def prepare_and_record(model, training_args):
        if not training_args.bf16:
            raise ValueError("campaign runs train under bf16 autocast (trainer.bf16=true)")
        promoted = prepare(model, training_args)
        if training_args.process_index == 0:
            payload = contract(model, training_args, promoted)
            path = Path(training_args.output_dir) / "precision-contract.json"
            check_existing_contract(path, payload)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2) + "\n")
        return promoted

    train_module.prepare_trainable_parameter_precision = prepare_and_record

    from vlm.train.vlm_trainer import VLMTrainer

    log = VLMTrainer.log

    def log_with_step_resources(self, logs, start_time=None):
        # Wall time per optimizer step and peak allocated memory since the previous
        # training record, the two figures the throughput benchmark reports.
        if "loss" in logs:
            import torch

            now, step = time.perf_counter(), int(self.state.global_step)
            mark = getattr(self, "_resource_log_mark", None)
            if mark is not None and step > mark[1]:
                logs["step_time_s"] = (now - mark[0]) / (step - mark[1])
            self._resource_log_mark = (now, step)
            if torch.cuda.is_available():
                logs["peak_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
                torch.cuda.reset_peak_memory_stats()
        result = log(self, logs, start_time)
        if os.environ.get("VLM_PUBLIC_TRAIN_METRICS") == "1" and self.is_world_process_zero():
            from public_training_metrics import emit_public_training_metrics

            emit_public_training_metrics(self.state)
        return result

    VLMTrainer.log = log_with_step_resources


def main() -> None:
    configure_sdpa_backends()
    install()
    from vlm.vlm import main_cli

    main_cli()


if __name__ == "__main__":
    main()
