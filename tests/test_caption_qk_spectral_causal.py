from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

SCRIPT = Path(__file__).parents[1] / "devtools" / "caption_qk_spectral_causal.py"
SPEC = importlib.util.spec_from_file_location("caption_qk_spectral_causal", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def weights(seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    query = torch.randn(8, 16, generator=generator)
    key = torch.randn(8, 16, generator=generator)
    return query, key


def test_global_qk_edit_realizes_selected_product_modes() -> None:
    query, key = weights()
    before = query.T @ key
    edit = MODULE.build_low_rank_edit(query, key, "qk_top3", alpha=1.0, seed=11)
    target = (edit.left * edit.values) @ edit.right.T

    report = MODULE.apply_query_only_edit(query, key, edit, ridge_epsilon=1.0e-8)

    achieved = query.T @ key - before
    assert torch.linalg.vector_norm(achieved - target) / torch.linalg.vector_norm(target) < 1e-4
    assert report["target_relative_residual"] < 1e-4


def test_random_mode_selection_is_reproducible_and_seeded() -> None:
    query, key = weights()
    first = MODULE.build_low_rank_edit(query, key, "qk_random3", alpha=1.0, seed=19)
    second = MODULE.build_low_rank_edit(query, key, "qk_random3", alpha=1.0, seed=19)
    different = MODULE.build_low_rank_edit(query, key, "qk_random3", alpha=1.0, seed=20)

    assert first.selected_indices == second.selected_indices
    assert first.selected_indices != different.selected_indices


def test_component_edits_are_finite_and_spectrum_decomposes() -> None:
    query, key = weights()
    spectrum = MODULE.head_spectrum(query, key)
    assert spectrum["decomposition_relative_error"] < 1e-5
    assert (
        abs(spectrum["symmetric_energy_fraction"] + spectrum["antisymmetric_energy_fraction"] - 1.0)
        < 1e-5
    )

    for variant in ("sym_top3", "sym_bottom3", "antisym_top6"):
        edited_query = query.clone()
        edit = MODULE.build_low_rank_edit(
            edited_query,
            key,
            variant,
            alpha=1.0,
            seed=23,
        )
        report = MODULE.apply_query_only_edit(
            edited_query,
            key,
            edit,
            ridge_epsilon=1.0e-6,
        )
        assert torch.isfinite(edited_query).all()
        assert report["query_relative_change"] >= 0.0
