"""Matched full-training precision control; legacy bypass is experiment-only."""

import argparse
import importlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

# Before d944e69 the transplanted Stage-1 tensors were rounded to the BF16 load
# dtype and only the freshly built patch connector stayed FP32 (787,456 elements
# in both finished legacy runs).
LEGACY_FP32_PREFIX = "model.connector."


def restore_legacy_bf16_storage(model) -> int:
    """Store every trainable tensor outside the connector in BF16, as before d944e69.

    d944e69 loads transplanted Stage-1 tensors in FP32, so skipping the FP32
    promotion alone left 617M of the 773M trainable elements in FP32 and the
    legacy arm no longer reproduced the direct BF16 AdamW updates it measures.
    Returns the number of demoted elements.
    """
    import torch

    demoted = 0
    for name, parameter in model.named_parameters():
        legacy_bf16 = parameter.requires_grad and not name.startswith(LEGACY_FP32_PREFIX)
        if legacy_bf16 and parameter.dtype != torch.bfloat16:
            demoted += parameter.numel()
            parameter.data = parameter.data.to(torch.bfloat16)
    return demoted


def trainable_elements_by_dtype(model) -> dict[str, int]:
    counts = Counter()
    for parameter in model.parameters():
        if parameter.requires_grad:
            counts[str(parameter.dtype)] += parameter.numel()
    return dict(counts)


def check_existing_contract(path: Path, payload: dict) -> None:
    """A resumed run must keep the parameter storage it started with."""
    if not path.exists():
        return
    saved = json.loads(path.read_text())
    for key in ("parameter_storage", "trainable_elements_by_dtype"):
        if saved.get(key) != payload[key]:
            raise ValueError(
                f"refusing to change {key} in an existing run: {saved.get(key)} -> {payload[key]}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parameter-storage", choices=("fp32", "bf16_legacy"), required=True)
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    if args.parameter_storage == "bf16_legacy":
        os.environ["VLM_ALLOW_LOW_PRECISION_MASTER"] = "1"
    from run_vlm_with_sdpa_backend import configure_sdpa_backends

    configure_sdpa_backends()
    train_module = importlib.import_module("vlm.train.train")
    prepare = train_module.prepare_trainable_parameter_precision

    def prepare_control(model, training_args):
        if training_args.deepspeed or training_args.fsdp or not training_args.bf16:
            raise ValueError("precision control requires ordinary DDP with BF16 autocast")
        if args.parameter_storage == "fp32":
            promoted = prepare(model, training_args)
        else:
            promoted = 0
            demoted = restore_legacy_bf16_storage(model)
            if training_args.process_index == 0:
                print(f"bf16_legacy: demoted {demoted} trainable elements to BF16", flush=True)
        counts = trainable_elements_by_dtype(model)
        if training_args.process_index == 0:
            payload = {
                "parameter_storage": args.parameter_storage,
                "trainable_elements_by_dtype": counts,
                "promoted_elements": promoted,
                "compute": "BF16 autocast in both arms",
                "note": "legacy arm deliberately reproduces old direct BF16 AdamW updates",
            }
            path = Path(training_args.output_dir) / "precision-contract.json"
            check_existing_contract(path, payload)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2) + "\n")
        return promoted

    train_module.prepare_trainable_parameter_precision = prepare_control
    from vlm.train.vlm_trainer import VLMTrainer

    create_optimizer = VLMTrainer.create_optimizer

    def create_audited_optimizer(self, model=None):
        result = create_optimizer(self, model)
        if getattr(self, "_precision_hooks_installed", False):
            return result
        self._precision_hooks_installed = True
        names = {id(p): n for n, p in self.model.named_parameters()}
        captured = []
        selected_steps = {0, 1, 10, 100, 1000, 5000, 10000, 20000, 22666}

        def before(opt, positional, named):
            captured.clear()
            if (
                int(self.state.global_step) not in selected_steps
                or not self.is_world_process_zero()
            ):
                return
            for group in opt.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    stride = max(1, p.numel() // 1024)
                    sample = p.detach().flatten()[::stride][:1024]
                    active = p.grad.detach().flatten()[::stride][:1024].ne(0)
                    captured.append(
                        (p, stride, sample.float().cpu().clone(), active.cpu(), group["lr"])
                    )

        def after(opt, positional, named):
            if not captured:
                return
            rows = []
            for p, stride, old, active, lr in captured:
                delta = p.detach().flatten()[::stride][:1024].float().cpu() - old
                rows.append(
                    {
                        "parameter": names[id(p)],
                        "dtype": str(p.dtype),
                        "lr": lr,
                        "sampled_elements": old.numel(),
                        "nonzero_gradient_elements": int(active.sum()),
                        "unchanged_nonzero_gradient_elements": int((active & delta.eq(0)).sum()),
                        "sampled_update_l2": float(delta.norm()),
                    }
                )
            path = Path(self.args.output_dir) / "actual-update-audit.jsonl"
            with path.open("a") as handle:
                handle.write(
                    json.dumps(
                        {
                            "step_before_update": int(self.state.global_step),
                            "scope": "rank0, at most 1024 strided coordinates per parameter; actual clipped gradients and optimizer state",
                            "rows": rows,
                        }
                    )
                    + "\n"
                )
            captured.clear()

        self.optimizer.register_step_pre_hook(before)
        self.optimizer.register_step_post_hook(after)
        return result

    VLMTrainer.create_optimizer = create_audited_optimizer
    log = VLMTrainer.log

    def log_with_step_resources(self, logs, start_time=None):
        # Per-step wall time and peak allocated memory since the previous training
        # record, so runs on different library stacks can be compared directly.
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
        return log(self, logs, start_time)

    VLMTrainer.log = log_with_step_resources
    from vlm.vlm import main_cli

    main_cli()


if __name__ == "__main__":
    main()
