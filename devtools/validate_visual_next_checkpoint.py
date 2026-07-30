"""Validate a complete four-rank ZeRO-2 + Energon campaign checkpoint."""

import argparse
import json
from pathlib import Path

MODEL_ARTIFACTS = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)


def validate_checkpoint(checkpoint: Path, expected_step: int, world_size: int = 4) -> None:
    if expected_step <= 0 or checkpoint.name != f"checkpoint-{expected_step}":
        raise ValueError(f"expected positive checkpoint-{expected_step}, got {checkpoint}")
    required = ("config.json", "trainer_state.json", "training_args.bin", "latest")
    missing = [name for name in required if not (checkpoint / name).is_file()]
    if missing:
        raise ValueError(f"incomplete checkpoint: missing {', '.join(missing)}")
    if not any((checkpoint / name).is_file() for name in MODEL_ARTIFACTS):
        raise ValueError("incomplete checkpoint: missing model weights/index artifact")

    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if int(state.get("global_step", -1)) != expected_step:
        raise ValueError(f"trainer_state global_step={state.get('global_step')} != {expected_step}")

    ds_state = checkpoint / f"global_step{expected_step}"
    if (checkpoint / "latest").read_text().strip() != ds_state.name:
        raise ValueError("incomplete ZeRO checkpoint: latest tag does not match expected step")
    if not ds_state.is_dir():
        raise ValueError(f"incomplete ZeRO checkpoint: missing {ds_state.name}")
    if not list(ds_state.glob("*model_states.pt")):
        raise ValueError("incomplete ZeRO checkpoint: missing model/scheduler state shard")
    optimizer_shards = list(ds_state.glob("*optim_states.pt"))
    if len(optimizer_shards) != world_size:
        raise ValueError(
            f"incomplete ZeRO checkpoint: expected {world_size} optimizer shards, "
            f"found {len(optimizer_shards)}"
        )
    # With the repository's DeepSpeed scheduler wrapper, scheduler state is
    # embedded in *model_states.pt. A custom scheduler instead writes scheduler.pt.
    if not (checkpoint / "scheduler.pt").is_file() and not list(ds_state.glob("*model_states.pt")):
        raise ValueError("incomplete checkpoint: missing scheduler state")

    for rank in range(world_size):
        for pattern in (f"rng_state_{rank}.pth", f"energon_state_rank{rank}.pt"):
            if not (checkpoint / pattern).is_file():
                raise ValueError(f"incomplete checkpoint: missing {pattern}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("expected_step", type=int)
    parser.add_argument("--world-size", type=int, default=4)
    args = parser.parse_args()
    validate_checkpoint(args.checkpoint, args.expected_step, args.world_size)
    print(f"validated complete checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
