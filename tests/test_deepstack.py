"""Official dummy_local semantics and shared-FFN external-interface controls."""

import copy

import pytest
import torch
from test_vision_lora import _tiny_vlm_config_kwargs
from transformers import Qwen3Config

from vlm.models import get_dynamic_vlm
from vlm.models.vision_distill_student import ArmCVisionEncoder, VisionDistillStudent


@pytest.fixture
def build(monkeypatch):
    dims = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=5,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=64,
        layer_types=["full_attention"] * 5,
    )

    def tower(*args, **kwargs):
        return ArmCVisionEncoder(
            VisionDistillStudent(Qwen3Config(**dims), teacher_dim=16, num_source_layers=5, arm="E")
        )

    monkeypatch.setattr(ArmCVisionEncoder, "from_stage1_checkpoint", tower)
    monkeypatch.setattr(ArmCVisionEncoder, "from_qwen_init", tower)

    def make(shared=False, deep=False, init="stage1"):
        cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
        kwargs = _tiny_vlm_config_kwargs()
        kwargs.update(dims)
        kwargs.update(
            eos_token_id=63,
            pad_token_id=0,
            bos_token_id=1,
            deepstack_layers=[1, 2, 3, 4] if deep else [],
            arm_e_shared_ffn=shared,
        )
        kwargs["vision_config"].update(
            hf_name="test-arm-e",
            # X-dist reads a Stage-1 checkpoint, X-none builds the untrained tower.
            armc_checkpoint="fake" if init == "stage1" else None,
            armc_init=None if init == "stage1" else "qwen",
            armc_init_source=None if init == "stage1" else "Qwen/Qwen3-0.6B",
            hidden_size=16,
            output_layer=-1,
            use_all_tokens=True,
        )
        kwargs["connector_config"] = dict(name="mlp_2_gelu", type="mlp")
        torch.manual_seed(123)
        model = cls(config_cls(**kwargs))
        model.requires_grad_(True)
        return model

    return make


def batch():
    ids = torch.tensor([[-200, 7, 8, 9, 63], [-200, 11, 12, 13, 63]])
    return dict(
        input_ids=ids,
        labels=ids.masked_fill(ids.lt(0), -100),
        attention_mask=torch.ones_like(ids),
        images=torch.randn(2, 6, 768),
        pixel_attention_mask=torch.tensor([[1] * 6, [1, 1, 0, 0, 0, 0]]),
        spatial_shapes=torch.tensor([[2, 3], [1, 2]]),
        use_cache=False,
    )


def test_shared_ffn_preserves_logits_and_sums_both_gradient_paths(build):
    base, shared = build().train(), build(shared=True).train()
    for visual, text in zip(
        base.model.vision_model.student.model.layers, base.model.layers, strict=True
    ):
        visual.mlp.load_state_dict(text.mlp.state_dict())
    shared.load_state_dict(
        {
            k: v
            for k, v in base.state_dict().items()
            if not (k.startswith("model.vision_model.") and ".mlp." in k)
        },
        strict=True,
    )
    data = batch()
    a, b = base(**data), shared(**data)
    torch.testing.assert_close(a.logits, b.logits)
    a.loss.backward()
    b.loss.backward()
    for visual, text, tied in zip(
        base.model.vision_model.student.model.layers,
        base.model.layers,
        shared.model.layers,
        strict=True,
    ):
        for vp, tp, sp in zip(
            visual.mlp.parameters(), text.mlp.parameters(), tied.mlp.parameters(), strict=True
        ):
            torch.testing.assert_close(sp.grad, vp.grad + tp.grad, atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("init", ["stage1", "qwen"])
def test_shared_ffn_tower_holds_no_ffn_of_its_own(build, init):
    """E1.1 X-dist / X-none: the tower runs the reader's FFN modules, not copies of them,
    so its trainable parameters are the visual-specific ones the native arms add."""
    base, shared = build(init=init), build(shared=True, init=init)
    tower_layers = shared.model.vision_model.student.model.layers
    for visual, text in zip(tower_layers, shared.model.layers, strict=True):
        assert visual.mlp.target[0] is text.mlp
    assert not [n for n, _ in shared.model.vision_model.named_parameters() if ".mlp." in n]
    assert not [
        k for k in shared.state_dict() if k.startswith("model.vision_model.") and ".mlp." in k
    ]
    tower_ffn = sum(
        p.numel()
        for layer in base.model.vision_model.student.model.layers
        for p in layer.mlp.parameters()
    )
    assert tower_ffn > 0
    assert sum(p.numel() for p in shared.parameters()) == (
        sum(p.numel() for p in base.parameters()) - tower_ffn
    )
    # Every other tower parameter (visual Q/K/V/O, norms, stem, readout) stays the tower's own.
    lm = {id(p) for p in shared.model.layers.parameters()}
    assert not lm & {id(p) for p in shared.model.vision_model.parameters()}


def test_dummy_is_addition_of_original_projected_rows_not_replacement(build):
    model = build(deep=True).train()
    before, after = {}, {}
    handles = []
    for index, layer in enumerate(model.model.layers):

        def capture_before(_m, args, i=index):
            before[i] = args[0].clone()

        def capture_after(_m, args, i=index):
            after[i] = args[0].clone()

        handles.append(layer.register_forward_pre_hook(capture_before, prepend=True))
        handles.append(layer.register_forward_pre_hook(capture_after))
    data = batch()
    model(**data).loss.backward()
    for handle in handles:
        handle.remove()
    source = model._deepstack_source
    torch.testing.assert_close(before[0], after[0], atol=0, rtol=0)
    for index in [1, 2, 3, 4]:
        torch.testing.assert_close(after[index], before[index] + source, atol=0, rtol=0)
    assert source[1, :4].eq(0).all()  # left padding for shorter image
    assert source[:, -4:].eq(0).all()  # never inject into text
    assert not torch.allclose(after[4], source)
    assert model.model.connector.projection_layer[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("deep", [False, True])
def test_cache_reload_repeated_images_and_text_only(build, shared, deep, tmp_path):
    model = build(shared=shared, deep=deep).eval()
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path).eval()
    assert set(model.state_dict()) == set(restored.state_dict())
    if shared:
        for v, t in zip(
            restored.model.vision_model.student.model.layers, restored.model.layers, strict=True
        ):
            assert v.mlp.target[0] is t.mlp
    data = batch()
    for shift in [0.0, 0.5]:
        kwargs = {
            k: v
            for k, v in data.items()
            if k not in ["labels", "input_ids", "use_cache", "attention_mask"]
        }
        kwargs["images"] = data["images"] + shift
        kwargs.update(
            inputs=data["input_ids"][:, :1],
            min_new_tokens=3,
            max_new_tokens=3,
            return_dict_in_generate=True,
            output_scores=True,
            do_sample=False,
        )
        cached = restored.generate(**kwargs, use_cache=True)
        uncached = restored.generate(**kwargs, use_cache=False)
        torch.testing.assert_close(cached.sequences, uncached.sequences)
        for a, b in zip(cached.scores, uncached.scores, strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(model(**data).logits, restored(**data).logits)
    text = dict(input_ids=data["input_ids"][:, 1:], use_cache=False)
    plain = build(shared=shared).eval()
    plain.load_state_dict(restored.state_dict(), strict=True)
    torch.testing.assert_close(restored(**text).logits, plain(**text).logits)


def test_zero_injection_matches_external_and_checkpoint_replay_rejected(build):
    plain, deep = build().eval(), build(deep=True).eval()
    deep.load_state_dict(plain.state_dict(), strict=True)
    data = batch()
    handle = deep.model.register_forward_pre_hook(
        lambda _m, _a: setattr(deep, "_deepstack_source", None)
    )
    torch.testing.assert_close(plain(**data).logits, deep(**data).logits, atol=0, rtol=0)
    handle.remove()
    deep.train().gradient_checkpointing_enable()
    with pytest.raises(ValueError, match="checkpoint replay"):
        deep(**copy.deepcopy(data))
