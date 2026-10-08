"""CPU unit tests for the visual-aux pair construction + target prep helpers
(spec: docs/superpowers/specs/2026-06-06-visual-aux-loss-design.md §2-3)."""

from types import SimpleNamespace

import pytest
import torch

from vlm.config.config_schema import ModelConfig, VisualAuxConfig
from vlm.models.modeling_vlm import (
    NextLatTransition,
    build_text_image_read_pairs,
    build_visual_aux_pairs,
    build_visual_next_blocks,
    compute_text_image_read_nce,
    compute_visual_next_loss,
    cross_image_observation_derangement,
    prepare_visual_aux_targets,
    visual_next_pair_metadata,
    visual_next_representations,
)
from vlm.vlm import validate_visual_aux_reload


def _row(spec: list[tuple[int, int]], length: int) -> torch.Tensor:
    """spec = [(block_id, n_positions), ...] laid out left to right; -1 fills."""
    row = torch.full((length,), -1, dtype=torch.long)
    cursor = 0
    for block_id, n in spec:
        row[cursor : cursor + n] = block_id
        cursor += n
    return row


def test_pairs_within_blocks_only():
    # row 0: text(2) | img0 patches(4) | text(1) | img1 patches(3) | pad(2)
    ids = torch.stack(
        [
            _row([(-1, 2), (0, 4), (-1, 1), (1, 3)], 12),
            _row([(-1, 12)], 12),  # text-only row (dummy image consumed zero-width)
        ]
    )
    flat_pos, segments = build_visual_aux_pairs(ids, num_target_rows=[4, 3])
    # img0: positions 2,3,4 predict rows 1,2,3 (position 5 = last patch, no target)
    # img1: positions 7,8 predict rows 1,2
    assert segments == [(0, 3), (1, 2)]
    assert flat_pos.tolist() == [2, 3, 4, 7, 8]


def test_pairs_second_batch_row_offset():
    L = 8
    ids = torch.stack([_row([(-1, L)], L), _row([(0, 5), (-1, 3)], L)])
    flat_pos, segments = build_visual_aux_pairs(ids, num_target_rows=[5])
    assert segments == [(0, 4)]
    assert flat_pos.tolist() == [L + 0, L + 1, L + 2, L + 3]


def test_truncated_block_keeps_valid_pairs():
    # img0 has 6 target rows but only 2 positions survived truncation:
    # both surviving positions still have real next-row targets (rows 1, 2).
    ids = _row([(-1, 1), (0, 2)], 3).unsqueeze(0)
    flat_pos, segments = build_visual_aux_pairs(ids, num_target_rows=[6])
    assert segments == [(0, 2)]
    assert flat_pos.tolist() == [1, 2]


def test_single_patch_and_empty():
    ids = _row([(0, 1), (-1, 4)], 5).unsqueeze(0)
    flat_pos, segments = build_visual_aux_pairs(ids, num_target_rows=[1])
    assert segments == [] and flat_pos.numel() == 0
    flat_pos, segments = build_visual_aux_pairs(
        torch.full((2, 5), -1, dtype=torch.long), num_target_rows=[]
    )
    assert segments == [] and flat_pos.numel() == 0


def test_left_padding_offsets():
    # left-padded row: pad(3) | img0(4) | text(1)
    ids = _row([(-1, 3), (0, 4), (-1, 1)], 8).unsqueeze(0)
    flat_pos, segments = build_visual_aux_pairs(ids, num_target_rows=[4])
    assert segments == [(0, 3)]
    assert flat_pos.tolist() == [3, 4, 5]


def test_aim_pixel_targets_zscore_and_shift():
    torch.manual_seed(0)
    img = torch.randn(4, 12, dtype=torch.float32) * 3.0 + 1.5
    tgt = prepare_visual_aux_targets("aim_pixel", [img], [(0, 3)])
    assert tgt.shape == (3, 12) and tgt.dtype == torch.float32
    # rows are img[1:4], each z-scored with the MAE formula (unbiased var, eps 1e-6)
    ref = img[1:4]
    ref = (ref - ref.mean(-1, keepdim=True)) / (ref.var(-1, keepdim=True) + 1e-6).sqrt()
    assert torch.allclose(tgt, ref, atol=1e-6)
    # shift guard: target row 0 is img[1], NOT img[0]
    assert not torch.allclose(tgt[0], (img[0] - img[0].mean()) / (img[0].var() + 1e-6).sqrt())


def test_nepa_targets_detached_and_normalized():
    e = torch.randn(5, 8, requires_grad=True)
    tgt = prepare_visual_aux_targets("nepa", [e], [(0, 4)])
    assert tgt.requires_grad is False  # stop-grad: MANDATORY (collapse guard)
    assert tgt.shape == (4, 8)
    assert torch.allclose(tgt.norm(dim=-1), torch.ones(4), atol=1e-5)
    ref = torch.nn.functional.normalize(e[1:5].detach().float(), dim=-1)
    assert torch.allclose(tgt, ref, atol=1e-6)


def test_multi_image_target_concat_order():
    a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    b = torch.arange(8, dtype=torch.float32).reshape(2, 4) + 100
    tgt = prepare_visual_aux_targets("nepa", [a, b], [(0, 2), (1, 1)])
    assert tgt.shape == (3, 4)
    raw = torch.cat([a[1:3], b[1:2]]).float()
    ref = torch.nn.functional.normalize(raw, dim=-1)
    assert torch.allclose(tgt, ref, atol=1e-6)


def test_unknown_objective_raises():
    with pytest.raises(ValueError, match="unknown visual_aux objective"):
        prepare_visual_aux_targets("flow_matching", [torch.ones(2, 4)], [(0, 1)])


def test_visual_next_blocks_mask_truncation_and_cross_image_pairs():
    ids = torch.tensor([[-1, 0, 0, 0, -1, 1, 1, -1], [2, 2, 2, -1, -1, -1, -1, -1]])
    blocks = build_visual_next_blocks(ids, [5, 2, 3])
    assert [(k, pos.tolist()) for k, pos in blocks] == [
        (0, [1, 2, 3]),  # tail rows 3:5 are masked by sequence truncation
        (1, [5, 6]),
        (2, [8, 9, 10]),  # row two receives the flattened sequence offset
    ]


def test_visual_next_blocks_reject_invalid_image_cursor_and_row_overrun():
    with pytest.raises(ValueError, match="no observation source"):
        build_visual_next_blocks(torch.tensor([[0, 0, 2, 2]]), [2, 2])
    with pytest.raises(ValueError, match="3 surviving rows but only 2"):
        build_visual_next_blocks(torch.tensor([[0, 0, 0]]), [2])


def test_next_nce_uses_all_same_image_candidates_and_shifted_labels():
    # Identity head and one-hot observations make the intended label i+1 exact.
    head = torch.nn.Identity()
    obs0 = torch.eye(4, requires_grad=True)
    obs1 = torch.eye(3, 4).roll(1, dims=1).requires_grad_(True)
    hidden = torch.cat((obs0.detach(), obs1.detach())).clone().requires_grad_(True)
    blocks = [(0, torch.arange(4)), (1, torch.arange(4, 7))]
    loss, metrics = compute_visual_next_loss(
        head, "next_nce", hidden, [obs0, obs1], blocks, temperature=0.01
    )
    # Current h_i equals observation i, not i+1, so shifted labels are deliberately
    # wrong here. This catches an accidental unshifted label arange(0, m-1).
    assert metrics["top1"].item() == 0.0
    assert metrics["valid_pairs"].item() == 5.0
    assert loss.item() > 50.0
    loss.backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert obs0.grad is None and obs1.grad is None  # candidate/target stop-gradient


def test_nextlat_is_d1_state_transition_with_graph_connected_native_input():
    torch.manual_seed(0)
    hidden = torch.randn(4, 5, requires_grad=True)
    observations = [torch.randn(4, 3, requires_grad=True)]
    transition = NextLatTransition(hidden_dim=5, observation_dim=3, mlp_dim=7)
    blocks = [(0, torch.arange(4))]
    loss, metrics = compute_visual_next_loss(transition, "nextlat", hidden, observations, blocks)
    assert loss.ndim == 0
    assert metrics["state_delta"] > 0
    assert metrics["prediction_error"] > 0
    loss.backward()
    assert hidden.grad is not None and hidden.grad[:-1].abs().sum() > 0
    assert observations[0].grad is not None
    assert torch.isfinite(observations[0].grad).all()
    assert observations[0].grad[1:].abs().sum() > 0  # realized z_{i+1} transition input


def test_nextlat_target_hidden_is_stopped_but_current_hidden_trains():
    hidden = torch.randn(2, 5, requires_grad=True)
    observation = torch.randn(2, 3, requires_grad=True)
    transition = NextLatTransition(hidden_dim=5, observation_dim=3, mlp_dim=7)
    loss, _ = compute_visual_next_loss(
        transition, "nextlat", hidden, [observation], [(0, torch.arange(2))]
    )
    loss.backward()
    assert hidden.grad is not None
    assert hidden.grad[0].abs().sum() > 0  # current state input
    assert hidden.grad[1].abs().sum() == 0  # stop-grad next-hidden target only


def test_nextlat_transition_exact_architecture_and_residual_forward():
    transition = NextLatTransition(hidden_dim=5, observation_dim=3, mlp_dim=7)
    assert [type(layer) for layer in transition.mlp] == [
        torch.nn.LayerNorm,
        torch.nn.Linear,
        torch.nn.GELU,
        torch.nn.Linear,
        torch.nn.GELU,
        torch.nn.Linear,
    ]
    assert transition.mlp[0].normalized_shape == (8,)
    assert transition.mlp[1].in_features == 8 and transition.mlp[1].out_features == 7
    assert transition.mlp[3].in_features == 7 and transition.mlp[3].out_features == 7
    assert transition.mlp[5].in_features == 7 and transition.mlp[5].out_features == 5
    h = torch.randn(2, 5)
    z = torch.randn(2, 3)
    expected = h + transition.mlp(torch.cat((h, z), dim=-1))
    assert torch.allclose(transition.transition(h, z), expected)


def test_nextlat_delta_zero_head_predicts_zero_not_identity_and_normalizes_target():
    head = NextLatTransition(4, 3, 6)
    for parameter in head.mlp.parameters():
        torch.nn.init.zeros_(parameter)
    hidden = torch.tensor([[1.0, 2.0, 3.0, 4.0], [3.0, 6.0, 9.0, 12.0]], requires_grad=True)
    observation = torch.randn(2, 3, requires_grad=True)
    loss, metrics = compute_visual_next_loss(
        head, "nextlat", hidden, [observation], [(0, torch.arange(2))], nextlat_delta=True
    )
    assert torch.equal(head.raw_delta(hidden[:1], observation[1:]), torch.zeros(1, 4))
    assert not torch.equal(head.transition(hidden[:1], observation[1:]), torch.zeros(1, 4))
    assert metrics["normalized_target_rms"].item() == pytest.approx(1.0)
    assert torch.isfinite(loss)


def test_nextlat_delta_gradient_contract_and_margin_head_gradient():
    class RecordingTransition(NextLatTransition):
        negative_inputs: list[tuple[bool, bool]]

        def __init__(self):
            super().__init__(4, 3, 6)
            self.negative_inputs = []

        def raw_delta(self, current_hidden, next_observation):
            self.negative_inputs.append(
                (current_hidden.requires_grad, next_observation.requires_grad)
            )
            return super().raw_delta(current_hidden, next_observation)

    head = RecordingTransition()
    hidden = torch.randn(6, 4, requires_grad=True)
    observations = [torch.randn(3, 3, requires_grad=True) for _ in range(2)]
    blocks = [(0, torch.arange(3)), (1, torch.arange(3, 6))]
    loss, metrics = compute_visual_next_loss(
        head, "nextlat", hidden, observations, blocks, nextlat_delta=True
    )
    loss.backward()
    assert metrics["margin_pairs"].item() == 4
    assert head.negative_inputs == [(True, True), (False, False), (True, True), (False, False)]
    assert hidden.grad is not None
    assert hidden.grad[[0, 1, 3, 4]].abs().sum() > 0  # positive current path
    assert hidden.grad[[2, 5]].abs().sum() == 0  # entire next-state target detached
    assert all(obs.grad is not None and obs.grad[1:].abs().sum() > 0 for obs in observations)
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_nextlat_stop_current_isolates_hidden_but_keeps_observation_and_head_gradients():
    head = NextLatTransition(4, 3, 6)
    hidden = torch.randn(6, 4, requires_grad=True)
    observations = [torch.randn(3, 3, requires_grad=True) for _ in range(2)]
    loss, metrics = compute_visual_next_loss(
        head,
        "nextlat",
        hidden,
        observations,
        [(0, torch.arange(3)), (1, torch.arange(3, 6))],
        nextlat_delta=True,
        nextlat_stop_current=True,
    )
    loss.backward()
    assert metrics["margin_pairs"].item() == 4
    assert hidden.grad is None or hidden.grad.abs().sum() == 0
    assert all(obs.grad is not None and obs.grad[1:].abs().sum() > 0 for obs in observations)
    assert all(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in head.parameters()
    )


@pytest.mark.parametrize("objective", ["nextlat", "next_nce"])
def test_nextlat_stop_current_requires_corrected_delta_objective(objective):
    with pytest.raises(ValueError, match="requires objective=nextlat and nextlat_delta=true"):
        compute_visual_next_loss(
            NextLatTransition(4, 3, 6),
            objective,
            torch.randn(2, 4),
            [torch.randn(2, 3)],
            [(0, torch.arange(2))],
            nextlat_stop_current=True,
        )


def test_nextlat_delta_scale_invariant_and_zero_delta_finite():
    head = NextLatTransition(4, 3, 6)
    hidden = torch.stack((torch.zeros(4), torch.tensor([1.0, -2.0, 3.0, -4.0])))
    observation = torch.randn(2, 3)
    _, base = compute_visual_next_loss(
        head, "nextlat", hidden, [observation], [(0, torch.arange(2))], nextlat_delta=True
    )
    _, scaled = compute_visual_next_loss(
        head,
        "nextlat",
        hidden * 7,
        [observation],
        [(0, torch.arange(2))],
        nextlat_delta=True,
    )
    assert base["target_norm"] == pytest.approx(scaled["target_norm"])
    zero_loss, zero = compute_visual_next_loss(
        head,
        "nextlat",
        torch.zeros(2, 4),
        [observation],
        [(0, torch.arange(2))],
        nextlat_delta=True,
    )
    assert torch.isfinite(zero_loss) and zero["finite"].item() == 1


def test_cross_image_derangement_has_no_identity_and_omits_singleton_shapes():
    observations = [torch.randn(3, 2), torch.randn(3, 2), torch.randn(4, 2)]
    blocks = [
        (0, torch.arange(3)),
        (1, torch.arange(3, 6)),
        (2, torch.arange(6, 10)),
    ]
    shuffled = cross_image_observation_derangement(observations, blocks)
    assert shuffled == {0: 1, 1: 0}
    assert all(source != target for source, target in shuffled.items())
    _, metrics = compute_visual_next_loss(
        NextLatTransition(4, 2, 6),
        "nextlat",
        torch.randn(4, 4),
        [observations[2]],
        [(0, torch.arange(4))],
        nextlat_delta=True,
    )
    assert metrics["margin_pairs"].item() == 0


def test_pair_metadata_and_future_patch_perturbation_are_causal():
    blocks = [(3, torch.tensor([4, 5, 6, 7]))]
    metadata = visual_next_pair_metadata(blocks)[0]
    assert metadata["image_index"] == 3
    assert metadata["current_positions"].tolist() == [4, 5, 6]
    assert metadata["target_positions"].tolist() == [5, 6, 7]
    assert metadata["candidate_labels"].tolist() == [1, 2, 3]

    # The i=0 transition consumes only (h_0, z_1): perturbing future z_2/z_3
    # cannot alter its post-head representation. (The NCE loss still correctly
    # uses all same-image patches as its candidate vocabulary.)
    transition = NextLatTransition(hidden_dim=5, observation_dim=3, mlp_dim=7)
    h = torch.randn(1, 5)
    obs = torch.randn(4, 3)
    _, pred = visual_next_representations(transition, "nextlat", h, obs[1:2])
    perturbed = obs.clone()
    perturbed[2:] += 1000.0
    _, pred_perturbed = visual_next_representations(transition, "nextlat", h, perturbed[1:2])
    assert torch.equal(pred, pred_perturbed)


def test_visual_next_no_image_anchor_touches_head_graph():
    head = torch.nn.Linear(4, 3)
    hidden = torch.randn(2, 4, requires_grad=True)
    loss, metrics = compute_visual_next_loss(head, "next_nce", hidden, [], [])
    assert loss.item() == 0.0
    assert set(metrics) >= {"top1", "entropy", "margin", "target_norm", "pred_norm"}
    loss.backward()
    assert all(p.grad is not None for p in head.parameters())


def test_read_nce_selects_first_text_query_and_preceding_image_in_packed_rows():
    hidden = torch.arange(18, dtype=torch.float32).reshape(1, 9, 2)
    shift_targets = torch.tensor([[-100, 10, 11, -100, -100, 20, 21, 22, -100]])
    block_ids = torch.tensor([[0, 0, -1, -1, 1, 1, -1, -1, -1]])

    queries, targets = build_text_image_read_pairs(hidden, shift_targets, block_ids)

    assert torch.equal(queries, hidden[0, [2, 6]])
    assert torch.equal(targets[0], hidden[0, [0, 1]].mean(0))
    assert torch.equal(targets[1], hidden[0, [4, 5]].mean(0))
    assert targets.requires_grad is False


def test_read_nce_gradients_enter_text_queries_not_stopped_image_targets():
    hidden = torch.zeros(2, 5, 3)
    hidden[0, 0] = torch.tensor([1.0, 0.0, 0.0])
    hidden[1, 0] = torch.tensor([0.0, 1.0, 0.0])
    hidden[0, 2] = torch.tensor([0.0, 1.0, 0.0])
    hidden[1, 2] = torch.tensor([1.0, 0.0, 0.0])
    hidden.requires_grad_(True)
    shift_targets = torch.tensor([[-100, 10, 11, -100, -100], [-100, 20, 21, -100, -100]])
    block_ids = torch.tensor([[0, 0, -1, -1, -1], [1, 1, -1, -1, -1]])
    head = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.eye(3))

    loss, metrics = compute_text_image_read_nce(
        head, hidden, shift_targets, block_ids, temperature=0.07
    )

    assert metrics["valid_pairs"].item() == 2
    assert metrics["top1_sum"].item() == 0
    loss.backward()
    assert hidden.grad is not None
    assert hidden.grad[:, 2].abs().sum() > 0
    assert hidden.grad[:, :2].abs().sum() == 0
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0


def test_read_nce_empty_batch_is_finite_and_anchors_head():
    head = torch.nn.Linear(4, 4)
    hidden = torch.randn(2, 3, 4, requires_grad=True)
    labels = torch.full((2, 3), -100)

    loss, metrics = compute_text_image_read_nce(head, hidden, labels, None)

    assert loss.item() == 0 and metrics["valid_pairs"].item() == 0
    assert metrics["finite"].item() == 1
    loss.backward()
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_visual_aux_reload_signature_rejects_arm_drift():
    requested = ModelConfig(
        name="test",
        visual_aux=VisualAuxConfig(objective="nextlat", observation="clip", head_hidden=512),
    )
    loaded = SimpleNamespace(
        visual_aux_objective="next_nce",
        visual_aux_observation="native",
        visual_aux_head_depth=2,
        visual_aux_head_hidden=512,
    )
    with pytest.raises(ValueError, match="checkpoint/run-config mismatch"):
        validate_visual_aux_reload(requested, loaded)


def test_visual_aux_reload_signature_accepts_same_arm():
    aux = VisualAuxConfig(objective="next_nce", observation="clip", head_hidden=512)
    requested = ModelConfig(name="test", visual_aux=aux)
    loaded = SimpleNamespace(
        visual_aux_objective="next_nce",
        visual_aux_observation="clip",
        visual_aux_head_depth=2,
        visual_aux_head_hidden=512,
        visual_aux_temperature=0.07,
        visual_aux_teacher_name="openai/clip-vit-base-patch16",
        visual_aux_teacher_out_size=224,
    )
    validate_visual_aux_reload(requested, loaded)


def test_nextlat_stop_current_reload_defaults_false_and_detects_mismatch():
    legacy = SimpleNamespace(
        visual_aux_objective="nextlat",
        visual_aux_observation="native",
        visual_aux_nextlat_delta=True,
        visual_aux_head_depth=2,
        visual_aux_head_hidden=2048,
    )
    validate_visual_aux_reload(
        ModelConfig(
            name="test", visual_aux=VisualAuxConfig(objective="nextlat", nextlat_delta=True)
        ),
        legacy,
    )
    requested = ModelConfig(
        name="test",
        visual_aux=VisualAuxConfig(
            objective="nextlat", nextlat_delta=True, nextlat_stop_current=True
        ),
    )
    with pytest.raises(ValueError, match="nextlat_stop_current"):
        validate_visual_aux_reload(requested, legacy)
