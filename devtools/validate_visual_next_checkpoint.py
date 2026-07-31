"""Validate a complete four-rank ZeRO-2 + Energon campaign checkpoint."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

MODEL_ARTIFACTS = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)
INDEX_ARTIFACTS = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


def _require_nonempty(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"incomplete checkpoint: missing or empty {label} ({path.name})")


def _load_small_torch_payload(path: Path, label: str) -> Any:
    _require_nonempty(path, label)
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(f"incomplete checkpoint: unreadable {label} ({path.name})") from error


def _validate_model_artifacts(checkpoint: Path) -> None:
    artifacts = [checkpoint / name for name in MODEL_ARTIFACTS if (checkpoint / name).is_file()]
    if not artifacts:
        raise ValueError("incomplete checkpoint: missing model weights/index artifact")
    for artifact in artifacts:
        _require_nonempty(artifact, "model artifact")
    for index_name in INDEX_ARTIFACTS:
        index_path = checkpoint / index_name
        if not index_path.is_file():
            continue
        try:
            index = json.loads(index_path.read_text())
            shard_names = set(index["weight_map"].values())
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"incomplete checkpoint: invalid model index {index_name}") from error
        if not shard_names or not all(isinstance(name, str) and name for name in shard_names):
            raise ValueError(f"incomplete checkpoint: invalid model index {index_name}")
        for shard_name in shard_names:
            _require_nonempty(checkpoint / shard_name, f"model shard referenced by {index_name}")


def validate_checkpoint(checkpoint: Path, expected_step: int, world_size: int = 4) -> None:
    if expected_step <= 0 or checkpoint.name != f"checkpoint-{expected_step}":
        raise ValueError(f"expected positive checkpoint-{expected_step}, got {checkpoint}")
    for name in ("config.json", "trainer_state.json", "training_args.bin", "latest"):
        _require_nonempty(checkpoint / name, "required artifact")
    _validate_model_artifacts(checkpoint)

    try:
        json.loads((checkpoint / "config.json").read_text())
        trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
    except json.JSONDecodeError as error:
        raise ValueError("incomplete checkpoint: invalid config/trainer JSON") from error
    if int(trainer_state.get("global_step", -1)) != expected_step:
        raise ValueError(
            f"incomplete checkpoint: trainer global_step={trainer_state.get('global_step')} "
            f"!= {expected_step}"
        )

    ds_state = checkpoint / f"global_step{expected_step}"
    if (checkpoint / "latest").read_text().strip() != ds_state.name:
        raise ValueError("incomplete ZeRO checkpoint: latest tag does not match expected step")
    if not ds_state.is_dir():
        raise ValueError(f"incomplete ZeRO checkpoint: missing {ds_state.name}")
    model_states = list(ds_state.glob("*model_states.pt"))
    if len(model_states) != 1:
        raise ValueError(
            f"incomplete ZeRO checkpoint: expected one model-state shard, found {len(model_states)}"
        )
    _require_nonempty(model_states[0], "DeepSpeed model state")
    try:
        metadata = torch.load(model_states[0], map_location="meta", weights_only=True)
    except Exception as error:
        raise ValueError("incomplete ZeRO checkpoint: unreadable model-state metadata") from error
    if not isinstance(metadata, Mapping):
        raise ValueError("incomplete ZeRO checkpoint: model-state payload is not a mapping")
    expected_metadata = {
        "global_steps": expected_step,
        "dp_world_size": world_size,
        "mp_world_size": 1,
    }
    for key, expected in expected_metadata.items():
        if int(metadata.get(key, -1)) != expected:
            raise ValueError(
                f"incomplete ZeRO checkpoint: model-state {key}={metadata.get(key)} != {expected}"
            )
    scheduler = metadata.get("lr_scheduler")
    if not isinstance(scheduler, Mapping) or not scheduler:
        scheduler = _load_small_torch_payload(checkpoint / "scheduler.pt", "scheduler state")
    if not isinstance(scheduler, Mapping) or not scheduler:
        raise ValueError("incomplete checkpoint: invalid scheduler state")
    if int(scheduler.get("last_epoch", -1)) != expected_step:
        raise ValueError(
            f"incomplete checkpoint: scheduler last_epoch={scheduler.get('last_epoch')} "
            f"!= {expected_step}"
        )

    optimizer_shards = list(ds_state.glob("*optim_states.pt"))
    if len(optimizer_shards) != world_size:
        raise ValueError(
            f"incomplete ZeRO checkpoint: expected {world_size} optimizer shards, "
            f"found {len(optimizer_shards)}"
        )
    for shard in optimizer_shards:
        _require_nonempty(shard, "optimizer state shard")

    for rank in range(world_size):
        rng_path = checkpoint / f"rng_state_{rank}.pth"
        rng = _load_small_torch_payload(rng_path, f"rank-{rank} RNG state")
        if not isinstance(rng, Mapping) or not {"python", "numpy", "cpu"}.issubset(rng):
            raise ValueError(f"incomplete checkpoint: invalid rank-{rank} RNG state")
        energon_path = checkpoint / f"energon_state_rank{rank}.pt"
        energon = _load_small_torch_payload(energon_path, f"rank-{rank} Energon state")
        if not isinstance(energon, Mapping):
            raise ValueError(f"incomplete checkpoint: invalid rank-{rank} Energon state")
        if energon.get("world_size") != world_size or energon.get("num_workers") != 8:
            raise ValueError(f"incomplete checkpoint: rank-{rank} Energon topology mismatch")
        if "loader_state" not in energon or "cumulative_local_samples" not in energon:
            raise ValueError(f"incomplete checkpoint: invalid rank-{rank} Energon state")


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
