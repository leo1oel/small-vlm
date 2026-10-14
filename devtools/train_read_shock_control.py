"""Matched Stage-2 read-shock control: schedule the text->image attention gate.

Every arm runs through this driver so the arms differ only in the schedule of
``model.config.cross_modal_text_image_gate`` (see install_xmodal_masks). The gate
is a function of the rank-identical optimizer step (HF ``state.global_step``,
the number of completed updates), set before every microbatch forward:

- ``step < block_steps``: g = 0, text rows cannot read image keys at any layer.
- then, over ``ramp_steps`` updates, g rises to 1 (``linear`` in g, or ``log``
  from ``ramp_start_gate`` to 1); ``ramp_steps=0`` opens fusion in one step.
- afterwards g = 1, the ordinary fused mask (bit-identical to the baseline).

``--block-steps 0 --ramp-steps 0`` is the baseline arm.
"""

import argparse
import json
import math
import sys
from pathlib import Path


def gate_at(step: int, block: int, ramp: int, shape: str, start_gate: float) -> float:
    if step < block:
        return 0.0
    if ramp <= 0 or step - block + 1 >= ramp:
        return 1.0
    fraction = (step - block + 1) / ramp
    if shape == "linear":
        return fraction
    return math.exp(math.log(start_gate) * (1.0 - fraction))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-steps", type=int, required=True)
    parser.add_argument("--ramp-steps", type=int, required=True)
    parser.add_argument("--ramp-shape", choices=("linear", "log"), default="linear")
    parser.add_argument("--ramp-start-gate", type=float, default=1e-3)
    args, remaining = parser.parse_known_args()
    if args.block_steps < 0 or args.ramp_steps < 0 or not 0 < args.ramp_start_gate < 1:
        raise ValueError("invalid gate schedule")
    sys.argv = [sys.argv[0], *remaining]

    from run_vlm_with_sdpa_backend import configure_sdpa_backends

    configure_sdpa_backends()
    from vlm.train.vlm_trainer import VLMTrainer

    def schedule(step: int) -> float:
        return gate_at(
            step, args.block_steps, args.ramp_steps, args.ramp_shape, args.ramp_start_gate
        )

    compute_loss = VLMTrainer.compute_loss

    def compute_loss_with_gate(self, model, inputs, *positional, **named):
        unwrapped = self.accelerator.unwrap_model(model)
        if not getattr(self, "_read_shock_schedule_written", False):
            self._read_shock_schedule_written = True
            if self.is_world_process_zero():
                path = Path(self.args.output_dir) / "read-shock-schedule.json"
                payload = {
                    **vars(args),
                    "gate_at_steps": {
                        str(s): schedule(s)
                        for s in (
                            0,
                            args.block_steps - 1,
                            args.block_steps,
                            args.block_steps + args.ramp_steps // 2,
                            args.block_steps + args.ramp_steps,
                        )
                    },
                }
                path.write_text(json.dumps(payload, indent=2) + "\n")
        unwrapped.config.cross_modal_text_image_gate = schedule(int(self.state.global_step))
        return compute_loss(self, model, inputs, *positional, **named)

    VLMTrainer.compute_loss = compute_loss_with_gate
    log = VLMTrainer.log

    def log_with_gate(self, logs, start_time=None):
        if "loss" in logs:
            # The record for update k was computed with the gate of step k - 1.
            logs["text_image_gate"] = schedule(int(self.state.global_step) - 1)
        return log(self, logs, start_time)

    VLMTrainer.log = log_with_gate
    from vlm.vlm import main_cli

    main_cli()


if __name__ == "__main__":
    main()
