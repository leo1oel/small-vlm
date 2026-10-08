"""Leaf tests for the 2D MRoPE generation rotary (importlib direct-load to skip
the ~90s `import vlm`). Verifies BIT-IDENTITY with stock Qwen3RotaryEmbedding on
1D positions (so understanding/text is unchanged) and correct axial behaviour."""

import importlib.util
from pathlib import Path

import pytest
import torch

_REPO = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, _REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen_rope = _load("gen_rope", "src/vlm/models/gen_rope.py")


def _qwen3_rotary():
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    cfg = Qwen3Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
    )
    return Qwen3RotaryEmbedding(cfg), cfg


def test_1d_bit_identical_to_stock_qwen3():
    base, _ = _qwen3_rotary()
    mrope = gen_rope.Gen2DRotaryEmbedding(base)
    x = torch.randn(2, 7, 8)  # (B,L,*) dummy for dtype/device
    pos = torch.stack([torch.arange(7), torch.arange(7)])  # (B=2, L=7)
    cos_b, sin_b = base(x, pos)
    cos_m, sin_m = mrope(x, pos)
    assert torch.equal(cos_b, cos_m), (cos_b - cos_m).abs().max()
    assert torch.equal(sin_b, sin_m), (sin_b - sin_m).abs().max()


def test_meta_materialization_rebuilds_stock_frequencies_deterministically():
    _, cfg = _qwen3_rotary()
    expected, _ = _qwen3_rotary()
    materialized = []

    for _ in range(3):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        with torch.device("meta"):
            mrope = gen_rope.Gen2DRotaryEmbedding(Qwen3RotaryEmbedding(cfg))
        mrope.to_empty(device="cpu")
        # Before the regression fix this buffer was uninitialized memory here.
        assert gen_rope.initialize_mrope_frequencies(mrope) == 1
        assert gen_rope.initialize_mrope_frequencies(mrope) == 0
        materialized.append(mrope.inv_freq.clone())

    for inv_freq in materialized:
        assert torch.equal(inv_freq, expected.inv_freq)
    assert torch.equal(materialized[0], materialized[1])
    assert torch.equal(materialized[1], materialized[2])


def test_inv_freq_is_persistent_and_round_trips(tmp_path):
    base, _ = _qwen3_rotary()
    mrope = gen_rope.Gen2DRotaryEmbedding(base)
    state = mrope.state_dict()
    assert "inv_freq" in state

    path = tmp_path / "rope.pt"
    torch.save(state, path)
    reloaded = gen_rope.Gen2DRotaryEmbedding(base)
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    assert torch.equal(reloaded.inv_freq, mrope.inv_freq)


def test_saving_meta_materialized_module_cannot_persist_uninitialized_memory():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    expected, cfg = _qwen3_rotary()
    with torch.device("meta"):
        mrope = gen_rope.Gen2DRotaryEmbedding(Qwen3RotaryEmbedding(cfg))
    mrope.to_empty(device="cpu")

    assert torch.equal(mrope.state_dict()["inv_freq"], expected.inv_freq)


@pytest.mark.parametrize("rope_type", ["linear", "yarn"])
def test_meta_reconstruction_respects_rope_scaling(rope_type):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    _, cfg = _qwen3_rotary()
    cfg.rope_parameters = {
        "rope_type": rope_type,
        "rope_theta": cfg.rope_parameters["rope_theta"],
        "factor": 2.0,
    }
    expected = Qwen3RotaryEmbedding(cfg)
    with torch.device("meta"):
        mrope = gen_rope.Gen2DRotaryEmbedding(Qwen3RotaryEmbedding(cfg))
    mrope.to_empty(device="cpu")
    mrope(torch.zeros(1, 2, 8), torch.arange(2).unsqueeze(0))

    assert torch.equal(mrope.inv_freq, expected.inv_freq)
    assert mrope.attention_scaling == expected.attention_scaling


def test_equal_axes_reduces_to_1d():
    base, _ = _qwen3_rotary()
    mrope = gen_rope.Gen2DRotaryEmbedding(base)
    x = torch.randn(1, 5, 8)
    pos1d = torch.arange(5)[None, :]  # (1,5)
    pos3 = pos1d[None].expand(3, 1, 5).contiguous()  # all axes equal
    cos1, sin1 = mrope(x, pos1d)
    mrope._mrope_positions = pos3
    cos3, sin3 = mrope(x, pos1d)  # passed pos ignored; stash used
    assert torch.equal(cos1, cos3)
    assert torch.equal(sin1, sin3)


def test_axial_distinguishes_h_and_w():
    base, _ = _qwen3_rotary()
    mrope = gen_rope.Gen2DRotaryEmbedding(base)
    x = torch.randn(1, 4, 8)
    # two tokens: (h=5,w=5) vs (h=5,w=9) -> only w differs -> cos must differ
    pos = torch.tensor([[[5, 5]], [[5, 5]], [[5, 9]]])  # (3,B=1,L=2)? build manually
    pos = torch.zeros(3, 1, 2, dtype=torch.long)
    pos[:, 0, 0] = torch.tensor([5, 5, 5])  # token0 t=h=w=5
    pos[:, 0, 1] = torch.tensor([5, 5, 9])  # token1 t=5,h=5,w=9 (w shifted)
    mrope._mrope_positions = pos
    cos, _ = mrope(x[:, :2], torch.zeros(1, 2, dtype=torch.long))
    assert not torch.allclose(cos[0, 0], cos[0, 1]), "w shift must change rotation"


def test_build_mrope_position_ids_shape_and_values():
    pos = gen_rope.build_mrope_position_ids(
        prefix_len=3, grid_h=2, grid_w=2, batch=2, device=torch.device("cpu")
    )
    assert pos.shape == (3, 2, 7)  # 3 prefix + 4 image
    # prefix: all axes equal arange
    assert torch.equal(pos[0, 0, :3], torch.tensor([0, 1, 2]))
    assert torch.equal(pos[1, 0, :3], torch.tensor([0, 1, 2]))
    assert torch.equal(pos[2, 0, :3], torch.tensor([0, 1, 2]))
    # image (prefix_len=3): t const=3; h=3+y; w=3+x; row-major k=0..3
    assert torch.equal(pos[0, 0, 3:], torch.tensor([3, 3, 3, 3]))  # t
    assert torch.equal(pos[1, 0, 3:], torch.tensor([3, 3, 4, 4]))  # h = 3 + k//2
    assert torch.equal(pos[2, 0, 3:], torch.tensor([3, 4, 3, 4]))  # w = 3 + k%2


def test_build_mixed_mrope_preserves_text_and_uses_xy_image_grid():
    scalar = torch.tensor([[0, 1, 2, 3, 4, 5]])
    blocks = torch.tensor([[-1, 0, 0, 0, 0, -1]])
    xy = [torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])]
    pos = gen_rope.build_mixed_mrope_position_ids(scalar, blocks, xy)

    assert pos.shape == (3, 1, 6)
    assert torch.equal(pos[:, 0, 0], torch.tensor([0, 0, 0]))
    assert torch.equal(pos[:, 0, 5], torch.tensor([5, 5, 5]))
    # Image starts at scalar position 1: t is constant, h/w follow (y, x).
    assert torch.equal(pos[0, 0, 1:5], torch.tensor([1, 1, 1, 1]))
    assert torch.equal(pos[1, 0, 1:5], torch.tensor([1, 1, 2, 2]))
    assert torch.equal(pos[2, 0, 1:5], torch.tensor([1, 2, 1, 2]))


def test_mrope_section_sums_to_d2():
    base, _ = _qwen3_rotary()
    mrope = gen_rope.Gen2DRotaryEmbedding(base)
    assert sum(mrope.mrope_section) == mrope.inv_freq.shape[0]
