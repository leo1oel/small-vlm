import importlib.util
from pathlib import Path

import pytest


def load():
    path = Path(__file__).parents[1] / "devtools/paper_public_part1.py"
    spec = importlib.util.spec_from_file_location("paper_public_part1", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def artifacts(*names):
    """Untracked analysis inputs; skip when this checkout does not have them."""
    paths = [Path(__file__).parents[1] / "artifacts" / name for name in names]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        pytest.skip(f"untracked artifacts absent: {missing}")
    return paths


def test_exact_table4_inventory_and_dimensions():
    m = load()
    assert len(m.CHECKPOINTS) == 11
    assert m.CHECKPOINTS["gemma12"][:2] == ("google/gemma-4-12B-it", 48)
    assert sum(k.startswith("neo") for k in m.CHECKPOINTS) == 4
    assert {"llava15_7", "qwen25vl_7"} <= m.CHECKPOINTS.keys()


def test_public_build_keeps_diagnostics_and_dependence_distinct():
    m = load()
    result = m.build(
        *artifacts("native_attentive_probe_strict9.csv", "mmvp_native_fusion_window_metrics.csv")
    )
    assert len(result["models"]) == 11
    assert "diagnostic only" in result["separation_notice"]
    assert (
        next(x for x in result["models"] if x["tag"] == "sail")["image_dependence"]["benchmark"]
        == "MMVP strict-pair accuracy"
    )
    assert next(x for x in result["models"] if x["tag"] == "llava15_7")["image_dependence"] is None


def test_combined_probe_inventory_includes_both_modular_references():
    m = load()
    probes, metrics, modular = artifacts(
        "native_attentive_probe_strict9.csv",
        "mmvp_native_fusion_window_metrics.csv",
        "encoder_backed_llm_attentive_probe.csv",
    )
    result = m.build(probes, metrics, modular_probes=modular)
    assert sum(x["verified_probe_rows"] for x in result["models"]) == 392
    for tag, expected in [("llava15_7", 1 / 32), ("qwen25vl_7", 1 / 28)]:
        model = next(x for x in result["models"] if x["tag"] == tag)
        assert abs(model["encoding_probe_90pct_depth"] - expected) < 1e-10


def test_mass_reader_skips_large_middle_and_rejects_truncated_output(tmp_path):
    import json

    import pytest

    m = load()
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps(
            {
                "protocol": {"model": "example", "revision": "abc"},
                "records": ["x" * 150000],
                "layerwise_mass": [{"layer": 1, "mean_image_mass": 0.3}],
            }
        )
    )
    result = m.read_mass(path)
    assert result["protocol"]["revision"] == "abc"
    assert result["layerwise_mass"][0]["mean_image_mass"] == 0.3
    assert result["n_images"] is None
    path.write_text(path.read_text()[:-1])
    with pytest.raises(ValueError, match="not a completed"):
        m.read_mass(path)
