import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from caption_o_subspace_audit import SubspaceCapture, change_message, geometry, subspaces
from test_caption_structure import inputs, tiny_model


def test_rectangular_svd_tracks_nullspace_and_attenuation():
    weight = torch.tensor([[4.0, 0, 0], [0, 1.0, 0]])
    spaces = subspaces(weight, 17)
    stats = geometry(torch.tensor([1.0, 2.0, 3.0]), weight, spaces)
    assert stats["pre_weak_fraction"] == pytest.approx(4 / 14)
    assert stats["pre_null_fraction"] == pytest.approx(9 / 14)
    assert stats["post_weak_fraction"] == pytest.approx(4 / 20)
    message = torch.tensor([[4.0, 2.0], [0.0, 0.0]])
    for mode, expected in (("top", [20**0.5, 0]), ("weak", [0, 20**0.5])):
        changed = change_message(message, mode, spaces)
        torch.testing.assert_close(changed[0], torch.tensor(expected))
        assert torch.equal(changed[1], torch.zeros(2))
    random = change_message(message, "random", spaces)
    torch.testing.assert_close(random.norm(dim=-1), message.norm(dim=-1))
    with pytest.raises(RuntimeError, match="zero projection"):
        change_message(torch.tensor([[0.0, 1.0]]), "top", spaces)


@pytest.mark.parametrize("route", ["none", "conditional_image_reader"])
@torch.no_grad()
def test_real_capture_reconstructs_o_and_patches_only_last_query(route):
    torch.set_num_threads(1)
    model = tiny_model(source_routed_attention_mode=route).eval()
    data = inputs()
    batch = prepare_backbone_batch(model, data["input_ids"], data["attention_mask"], None, data)
    bare = run_prepared_backbone(model, batch).last_hidden_state
    capture = SubspaceCapture(model, (1, 2))
    try:
        identity = run_prepared_backbone(model, batch, capture).last_hidden_state
        torch.testing.assert_close(identity, bare, atol=1e-6, rtol=1e-6)
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            torch.testing.assert_close(
                capture.image_head_outputs[i] @ attn.o_proj.weight.T,
                capture.image_outputs[i],
                atol=1e-6,
                rtol=1e-5,
            )
            if route != "none":
                torch.testing.assert_close(
                    capture.pre_reader[i] @ attn.conditional_image_o_proj.weight.T,
                    capture.extra[i],
                    atol=1e-6,
                    rtol=1e-5,
                )
        assert max(capture.closure.values()) < 1e-5
        capture.patch_layers = {1, 2}
        for branch in ["base"] if route == "none" else ["base", "reader"]:
            capture.branch = branch
            for mode in ("zero", "gain2", "top", "weak", "random"):
                capture.mode = mode
                changed = run_prepared_backbone(model, batch, capture).last_hidden_state
                torch.testing.assert_close(changed[:, :-1], bare[:, :-1], atol=0, rtol=0)
                assert not torch.allclose(changed[:, -1], bare[:, -1])
                assert changed.isfinite().all()
    finally:
        capture.close()
    torch.testing.assert_close(run_prepared_backbone(model, batch).last_hidden_state, bare)
