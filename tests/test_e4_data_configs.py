from pathlib import Path

import yaml

CONFIG = Path(__file__).parents[1] / "src/vlm/config"


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIG / name).read_text())


def test_e4_sources_inherit_arm_e_reference_without_arm_c_names() -> None:
    for case in ("cc12m", "dcvlm-subset", "equal-mixture"):
        config = _load(f"exp-e4-data-{case}.yaml")
        assert (
            config["defaults"][0] == "exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-imagenet-s1"
        )
        assert "arm-c" not in config["trainer"]["run_name"]


def test_e4_three_way_mixture_names_each_source_once() -> None:
    config = _load("exp-e4-data-equal-mixture.yaml")
    assert tuple(config["dataset"]["sources"]) == ("imagenet", "dcvlm", "cc12m")
    assert config["dataset"]["type"] == "vision_distill_mix"
