"""Actual tiny-Qwen forwards for optimization and constant-logit controls."""

from types import SimpleNamespace

import torch
from test_source_routed_attention import _build, _image_encoder_mask, _set_masks
from test_vision_lora import _build_separate_image_reader_lm, _set_separate_reader_image_mask

from vlm.models.modeling_vlm import _image_reader_gain, init_separate_image_readers
from vlm.train.optimizer import configure_optimizers
from vlm.train.training_arguments import TrainingArguments


def test_constant_bias_matches_explicit_post_qk_mask_and_preserves_image_queries():
    model = _build("image_bias", layers=1).eval()
    baseline = _build("none", layers=1).eval()
    baseline.load_state_dict(
        {k: v for k, v in model.state_dict().items() if "source_balance" not in k}
    )
    bias = torch.tensor([-0.7, 0.3, 1.2, 2.4])
    model.layers[0].self_attn.source_balance.data.copy_(bias)
    image = torch.tensor([[[True], [False], [True], [False], [False]]])
    mask = _image_encoder_mask(image)
    x = torch.randn(1, 5, 32)
    explicit = torch.zeros_like(mask, dtype=x.dtype).masked_fill(~mask, torch.finfo(x.dtype).min)
    explicit = explicit.expand(-1, 4, -1, -1).clone()
    edges = (~image.squeeze(-1))[:, None, :, None] & image.squeeze(-1)[:, None, None, :]
    explicit = explicit + edges * bias[None, :, None, None]
    _set_masks(model, image)
    _set_masks(baseline, image)
    actual = model(inputs_embeds=x, attention_mask=mask, use_cache=False).last_hidden_state
    expected = baseline(inputs_embeds=x, attention_mask=explicit, use_cache=False).last_hidden_state
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    plain = baseline(inputs_embeds=x, attention_mask=mask, use_cache=False).last_hidden_state
    torch.testing.assert_close(actual[:, [0, 2]], plain[:, [0, 2]])
    assert not torch.allclose(actual[:, [1, 3, 4]], plain[:, [1, 3, 4]])
    actual[:, -1].square().mean().backward()
    assert model.layers[0].self_attn.source_balance.grad.abs().sum() > 0


def test_log_gain_starts_at_one_and_matches_linear_gain_one():
    model = _build_separate_image_reader_lm(reuse_native_projections=True).eval()
    clone = _build_separate_image_reader_lm(reuse_native_projections=True).eval()
    model.config.separate_image_reader_gain_parameterization = "log"
    model.config.separate_image_reader_gain_init = 1.0
    init_separate_image_readers(model)
    clone.load_state_dict(model.state_dict())
    for block in clone.layers:
        block.self_attn.image_reader_head_gain.data.fill_(1.0)
    mask = torch.tensor([[[True], [True], [False], [False], [False]]])
    _set_separate_reader_image_mask(model, mask)
    _set_separate_reader_image_mask(clone, mask)
    x = torch.randn(1, 5, model.config.hidden_size)
    a = model(inputs_embeds=x, use_cache=False).last_hidden_state
    b = clone(inputs_embeds=x, use_cache=False).last_hidden_state
    torch.testing.assert_close(a, b)
    a[:, -1].square().mean().backward()
    for block in model.layers:
        assert block.self_attn.image_reader_head_gain.grad.abs().sum() > 0
    parameter = torch.nn.Parameter(torch.tensor([-1.0, 0.0, 1.0]))
    result = _image_reader_gain(
        SimpleNamespace(image_reader_head_gain=parameter, config=model.config)
    )
    torch.testing.assert_close(result, torch.tensor([0.36787944, 1.0, 2.7182818]))


def test_optimizer_scales_only_requested_reader_and_visual_parameters(tmp_path):
    model = _build("image_bias", layers=1)
    model.config.visual_parameter_lr_multiplier = 10
    model.config.source_image_bias_lr_multiplier = 100
    args = TrainingArguments(
        output_dir=str(tmp_path), learning_rate=2e-5, language_model_lr=2e-5, report_to=[]
    )
    groups = configure_optimizers(model, args)
    by_id = {id(p): group["lr"] for group in groups for p in group["params"]}
    attention = model.layers[0].self_attn
    assert by_id[id(attention.source_balance)] == 2e-3
    assert by_id[id(attention.q_proj.proj_visual.weight)] == 2e-4
    assert by_id[id(attention.q_proj.weight)] == 2e-5
    assert len(by_id) == sum(len(group["params"]) for group in groups)


def test_text_copy_o_and_unit_log_gain_have_identical_initial_function():
    gain = _build_separate_image_reader_lm(reuse_native_projections=True).eval()
    independent = _build_separate_image_reader_lm(reuse_native_kv=True, reuse_native_o=False).eval()
    missing, unexpected = independent.load_state_dict(
        {k: v for k, v in gain.state_dict().items() if "image_reader_" not in k}, strict=False
    )
    assert not unexpected
    assert all("image_reader_o_proj" in k for k in missing)
    gain.config.separate_image_reader_gain_parameterization = "log"
    gain.config.separate_image_reader_gain_init = 1.0
    independent.config.separate_image_reader_o_init = "text_copy"
    init_separate_image_readers(gain)
    init_separate_image_readers(independent)
    image = torch.tensor([[[True], [False], [True], [False], [False]]])
    _set_separate_reader_image_mask(gain, image)
    _set_separate_reader_image_mask(independent, image)
    x = torch.randn(1, 5, gain.config.hidden_size)
    torch.testing.assert_close(
        gain(inputs_embeds=x, use_cache=False).last_hidden_state,
        independent(inputs_embeds=x, use_cache=False).last_hidden_state,
    )


def test_bias_calibration_hits_headwise_target_not_sigmoid_of_average():
    from paper_reader_train import calibrated_bias

    odds = torch.tensor([[-9.0, -8.0, -5.0, 3.0], [4.0, 1.0, 0.0, -2.0]])
    bias = calibrated_bias(odds)
    torch.testing.assert_close(
        (odds + bias[:, None]).sigmoid().mean(-1), torch.full((2,), 0.45), atol=1e-5, rtol=0
    )
    assert bias[0] > bias[1]
