"""Direct final-patch distillation, without Stage1/expert/reader modules."""

import torch
from test_vision_lora import _tiny_vlm_config_kwargs

from vlm.models import get_dynamic_vlm


def test_final_only_native_recipe_has_no_unused_layerwise_head(tmp_path):
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(
        num_hidden_layers=28,
        layer_types=["full_attention"] * 28,
        visual_distill=True,
        visual_distill_method="siglip2_final",
        visual_distill_teacher_dim=3,
        visual_distill_native_stage1_recipe=True,
        visual_distill_native_layerwise_weight=0.0,
    )
    model = cls(config_cls(**kwargs))
    assert model.visual_distill_head.layers == []
    assert not hasattr(model.visual_distill_head, "layerwise_projection")

    class Teacher:
        def align_to(self, *args):
            pass

        def encode_naflex(self, patches, *args):
            return patches[..., :3]

    model._distill_teacher = [Teacher()]
    raw = torch.rand(2, 768)
    hidden = torch.randn(1, 3, 32, requires_grad=True)
    loss, components = model.compute_distill_loss(
        {}, hidden, torch.tensor([[0, 0, -1]]), [raw], [torch.tensor([[0, 0], [1, 0]])]
    )
    expected = (
        0.1 * components["retention_amplitude_sum"] / components["retention_amplitude_count"]
        + 0.9 * components["retention_direction_sum"] / components["retention_direction_count"]
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(p.grad is not None for p in model.visual_distill_head.parameters())
    assert hidden.grad[:, :2].abs().sum() > 0
    assert hidden.grad[:, 2:].abs().sum() == 0
    model.save_pretrained(tmp_path)
    loaded = cls.from_pretrained(tmp_path)
    assert loaded.visual_distill_head.layers == []
    assert not hasattr(loaded.visual_distill_head, "layerwise_projection")


def test_direct_final_geometry_gradients_and_empty_anchor():
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(
        visual_distill=True,
        visual_distill_method="siglip2_final",
        visual_distill_teacher_dim=3,
        visual_distill_weight=1.0,
    )
    model = cls(config_cls(**kwargs))
    assert model.visual_distill_head.layers == []
    assert not any("visual_o" in k or "reader" in k for k in model.state_dict())

    class Teacher:
        calls = 0

        def align_to(self, *args):
            pass

        def encode_naflex(self, patches, mask, shapes):
            self.calls += 1
            torch.testing.assert_close(patches[0, :6], raw * 2 - 1)
            assert mask.sum() == 6 and shapes.tolist() == [[2, 3]]
            return patches[..., :3]

    teacher = Teacher()
    model._distill_teacher = [teacher]
    raw = torch.rand(6, 768)
    coords = torch.tensor([[x, y] for y in range(2) for x in range(3)])
    hidden = torch.randn(1, 8, 32, requires_grad=True)
    intermediate = torch.randn_like(hidden, requires_grad=True)
    blocks = torch.tensor([[0, 0, 0, 0, 0, 0, -1, -1]])
    loss, components = model.compute_distill_loss(
        {1: intermediate}, hidden, blocks, [raw], [coords]
    )
    loss.backward()
    assert torch.isfinite(loss) and loss > 0 and teacher.calls == 1
    assert hidden.grad[:, :6].abs().sum() > 0 and hidden.grad[:, 6:].abs().sum() == 0
    assert intermediate.grad is None
    assert model.visual_distill_head.proj.weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    empty, empty_components = model.compute_distill_loss({}, hidden, None, None, None)
    empty.backward()
    assert empty.item() == 0 and components.keys() == empty_components.keys()
    assert model.visual_distill_head.proj.weight.grad is not None
    assert teacher.calls == 1


def test_direct_native_rope_mask_and_generation_reload(tmp_path):
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(
        vocab_size=64,
        eos_token_id=63,
        pad_token_id=0,
        bos_token_id=1,
        native_image_rope=True,
        vision_distill_transplant=False,
        vision_distill_transplant_mrope_section=[2, 1, 1],
        cross_modal_mask_mode="image_encoder",
        cross_modal_mask_window=[1, 2],
    )
    model = cls(config_cls(**kwargs)).eval()
    ids = torch.tensor([[-200, 10, 11]])
    batch = dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        images=[torch.rand(4, 48)],
        image_position_ids=[torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])],
    )
    with torch.no_grad():
        expected = model(**batch).logits
        generated = model.generate(
            ids,
            **{k: v for k, v in batch.items() if k != "input_ids"},
            max_new_tokens=3,
            do_sample=False,
        )
    assert expected.shape[1] == 6
    for layer in model.model.layers:
        assert getattr(layer.self_attn, "_xmodal_mask", None) is None
    model.save_pretrained(tmp_path)
    loaded = cls.from_pretrained(tmp_path).eval()
    assert loaded.config.native_image_rope and not loaded.config.vision_distill_transplant
    with torch.no_grad():
        torch.testing.assert_close(loaded(**batch).logits, expected)
        actual = loaded.generate(
            ids,
            **{k: v for k, v in batch.items() if k != "input_ids"},
            max_new_tokens=3,
            do_sample=False,
        )
    assert torch.equal(generated, actual)


def test_continued_distill_teacher_keeps_load_dtype_with_fp32_readout():
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(
        vision_distill_continue=True,
        vision_distill_continue_teacher_dim=3,
        vision_distill_continue_max_patches=16,
    )
    model = cls(config_cls(**kwargs))
    assert model.continued_distill_projection.weight.dtype == torch.float32

    class Teacher:
        compute_dtype = torch.bfloat16
        aligned = []

        def align_to(self, device, dtype):
            self.aligned.append(dtype)

        def encode_naflex(self, patches, *args):
            return patches[..., :3].float()

    model._continued_distill_teacher = [Teacher()]
    raw = torch.rand(2, 768)
    hidden = torch.randn(1, 3, 32)
    loss, _ = model.compute_continued_distill_loss(
        {}, hidden, torch.tensor([[0, 0, -1]]), [raw], [torch.tensor([[0, 0], [1, 0]])]
    )
    assert torch.isfinite(loss)
    assert Teacher.aligned == [torch.bfloat16]
