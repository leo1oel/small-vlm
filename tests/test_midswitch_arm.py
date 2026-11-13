"""The mid-switch arm of the paper's section 6 2x2: N-dist whose image rows switch from the
image-specific attention projections to the text ones after layer 14 of 28.

``exp-campaign-n-midswitch`` is ``exp-campaign-n-dist`` with ``model.visual_expert.layers``
set to 0-13, so ARM-E's visual Q/K/V/O siblings exist in layers 1-14 only and every row of
layers 15-28, image or text, runs the text projections. Norms and FFN are shared in N-dist
already, and the image_encoder mask and the 2D image RoPE are untouched. These tests check,
on a tiny native model switched after layer 2 of 4, that the switched model equals N-dist
whose visual projections above the switch are copies of the text ones (forward and
gradients), that the layers below the switch still route image rows through their visual
projections, that no parameter is added, that a checkpoint rebuilds the same structure, and
that the Stage-1 transplant keeps the visual projections below the switch and drops the ones
above it. The off path is N-dist itself, whose config this arm leaves unchanged
(``tests/test_campaign.py`` checks the two recipes differ by the layer list alone).
"""

import copy
import types

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from hydra import compose, initialize_config_dir
from safetensors.torch import save_file
from test_route_selfdistill import LAYERS, batch, native
from test_vision_distill_stage1 import _qwen_config

from vlm.models.modeling_vlm import install_visual_experts
from vlm.models.vision_distill_student import (
    VisionDistillStudent,
    transplant_vision_distill_checkpoint,
)
from vlm.train.optimizer import configure_optimizers
from vlm.train.set_trainable import set_trainable_params
from vlm.train.throughput import install_routed_expert_select
from vlm.vlm import CONFIG_PATH, load_model

SWITCH = 2  # visual Q/K/V/O in layers 1-2 of the tiny model's 4, text weights in 3-4
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def _layer(key):
    return int(key.split(".")[2])


def perturbed_native():
    """N-dist's structure with every visual projection moved off its text twin."""
    model = native().eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".proj_visual." in name:
                parameter.add_(0.2 * torch.randn_like(parameter))
    return model


def switched_from(full):
    """The mid-switch arm on ``full``'s weights; the visual projections above the switch
    have nowhere to load, which is the only difference between the two state dicts."""
    model = native(visual_expert_layers=list(range(SWITCH))).eval()
    missing, unexpected = model.load_state_dict(full.state_dict(), strict=False)
    assert not missing
    assert unexpected and all(
        ".proj_visual." in key and _layer(key) >= SWITCH for key in unexpected
    )
    return model


def visual_as_text(full, layers):
    """``full`` with the visual projections of ``layers`` replaced by copies of the text ones."""
    model = copy.deepcopy(full)
    with torch.no_grad():
        for index in layers:
            attention = model.model.layers[index].self_attn
            for name in PROJECTIONS:
                projection = getattr(attention, name)
                projection.proj_visual.weight.copy_(projection.weight)
                if projection.bias is not None:
                    projection.proj_visual.bias.copy_(projection.bias)
    return model


def test_visual_attention_exists_only_below_the_switch_and_nothing_is_added():
    full = perturbed_native()
    switched = switched_from(full)
    for index, layer in enumerate(switched.model.layers):
        present = [hasattr(getattr(layer.self_attn, name), "proj_visual") for name in PROJECTIONS]
        assert present == [index < SWITCH] * len(PROJECTIONS), index
    routed = switched.model._visual_routed_modules
    assert len(routed) == SWITCH * len(PROJECTIONS)
    assert all(module._visual_sibling_attr == "proj_visual" for module in routed)
    switched_names = {name for name, _ in switched.named_parameters()}
    full_names = {name for name, _ in full.named_parameters()}
    assert switched_names < full_names
    assert {name for name in full_names - switched_names} == {
        name for name in full_names if ".proj_visual." in name and _layer(name) >= SWITCH
    }
    assert switched.config.visual_expert_layers == list(range(SWITCH))
    # Norms and FFN are shared with text in both, and the mask and RoPE are N-dist's.
    assert not switched.config.visual_expert_norm and not switched.config.visual_expert_ffn
    assert switched.config.cross_modal_mask_mode == full.config.cross_modal_mask_mode
    assert switched.config.cross_modal_mask_window == [1, LAYERS]
    assert type(switched.model.rotary_emb) is type(full.model.rotary_emb)


def test_image_rows_above_the_switch_run_the_text_projections():
    data = batch()
    full = perturbed_native()
    switched = switched_from(full)
    with torch.no_grad():
        actual = switched(**data).logits
        expected = visual_as_text(full, range(SWITCH, LAYERS))(**data).logits
        native_logits = full(**data).logits
        all_text = visual_as_text(full, range(LAYERS))(**data).logits
    # Exactly N-dist with its upper visual projections equal to the text ones.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The upper visual projections did matter to N-dist, and the lower ones still do here.
    assert not torch.allclose(actual, native_logits, atol=1e-4)
    assert not torch.allclose(actual, all_text, atol=1e-4)


def test_lower_layers_keep_routing_image_rows_and_text_rows_never_use_a_visual_projection():
    data = batch()
    switched = switched_from(perturbed_native())
    with torch.no_grad():
        before = switched(**data, output_hidden_states=True).hidden_states
        switched.model.layers[0].self_attn.q_proj.proj_visual.weight.add_(0.5)
        after = switched(**data, output_hidden_states=True).hidden_states
    # Each sample is four image rows (the sentinel's patches) and then text. Moving layer
    # 1's visual Q moves exactly the image rows' layer-1 output: text queries use the text
    # Q, and the image keys and values they read in layer 1 do not depend on any Q.
    changed = (after[1] - before[1]).abs().amax(-1) > 0
    image = torch.zeros_like(changed)
    image[:, :4] = True
    assert torch.equal(changed, image)


def test_gradients_match_n_dist_whose_upper_visual_projections_are_the_text_ones():
    data = batch()
    full = perturbed_native()
    switched = switched_from(full).train()
    reference = visual_as_text(full, range(SWITCH, LAYERS)).train()
    switched(**data).loss.backward()
    reference(**data).loss.backward()
    grads = {name: p.grad for name, p in switched.named_parameters() if p.grad is not None}
    ref = {name: p.grad for name, p in reference.named_parameters() if p.grad is not None}
    for name, grad in grads.items():
        assert torch.isfinite(grad).all(), name
        expected = ref[name]
        index = _layer(name) if name.startswith("model.layers.") else -1
        if index >= SWITCH and any(f".{p}.weight" in name for p in PROJECTIONS):
            # Above the switch the one text projection carries both modalities' rows,
            # N-dist's text and visual gradients together.
            sibling = name.replace(".weight", ".proj_visual.weight")
            expected = expected + ref[sibling]
            assert ref[sibling].abs().sum() > 0
        torch.testing.assert_close(grad, expected, atol=1e-5, rtol=1e-4, msg=name)
    assert set(grads) == {name for name in ref if not name.endswith(".proj_visual.weight")} | {
        name for name in ref if name.endswith(".proj_visual.weight") and _layer(name) < SWITCH
    }


def test_select_lever_and_scorer_backbone_keep_the_switched_forward():
    data = batch()
    full = perturbed_native()
    switched = switched_from(full)
    with torch.no_grad():
        eager = switched(**data).logits
    install_routed_expert_select(switched)
    media = {"images": data["images"], "image_position_ids": data["image_position_ids"]}
    with torch.no_grad():
        selected = switched(**data).logits
        prepared = prepare_backbone_batch(
            switched, data["input_ids"], data["attention_mask"], data["labels"], media
        )
        hidden = run_prepared_backbone(switched, prepared).last_hidden_state
    torch.testing.assert_close(selected, eager, rtol=0, atol=0)
    torch.testing.assert_close(switched.lm_head(hidden), eager, atol=1e-5, rtol=1e-5)


def test_visual_projections_below_the_switch_are_force_trained_and_reach_the_optimizer():
    switched = switched_from(perturbed_native())
    set_trainable_params(
        switched,
        types.SimpleNamespace(
            train_language_model=True, train_vision_model=True, train_connector=True
        ),
    )
    trainer_config = types.SimpleNamespace(
        visual_encoder_lr=1.0,
        visual_encoder_wd=0.0,
        language_model_lr=2.0,
        language_model_wd=0.0,
        connector_lr=3.0,
        connector_wd=0.0,
        visual_aux_head_lr=None,
        visual_aux_head_wd=None,
        cross_modal_value_gate_lr=4.0,
        cross_modal_logit_lr=5.0,
        learning_rate=9.0,
        weight_decay_matrices_only=False,
    )
    groups = configure_optimizers(switched, trainer_config)
    grouped = {id(p) for group in groups for p in group["params"]}
    trainable = [(name, p) for name, p in switched.named_parameters() if p.requires_grad]
    assert all(id(p) in grouped for _, p in trainable)
    visual = [name for name, _ in trainable if ".proj_visual." in name]
    assert len(visual) == SWITCH * len(PROJECTIONS)
    assert all(_layer(name) < SWITCH for name in visual)


def test_checkpoint_rebuilds_the_switch(tmp_path):
    data = batch()
    switched = switched_from(perturbed_native())
    switched.save_pretrained(tmp_path)
    # _attn_implementation never serializes; inference's load_model picks sdpa_xmodal
    # from the saved cross-modal mask, as this does.
    restored = (
        type(switched)
        .from_pretrained(tmp_path, attn_implementation=switched.config._attn_implementation)
        .eval()
    )
    assert restored.config.visual_expert_layers == list(range(SWITCH))
    saved, loaded = switched.state_dict(), restored.state_dict()
    assert set(loaded) == set(saved)
    for name in saved:
        torch.testing.assert_close(loaded[name], saved[name], atol=0, rtol=0, msg=name)
    with torch.no_grad():
        torch.testing.assert_close(restored(**data).logits, switched(**data).logits)


def test_transplant_keeps_stage1_visual_attention_below_the_switch_only(tmp_path):
    source = VisionDistillStudent(_qwen_config(2), teacher_dim=8, num_source_layers=2, arm="E")
    with torch.no_grad():
        # Stage-1 trained the visual projections away from the text ones they copied.
        for name, parameter in source.named_parameters():
            if ".proj_visual." in name:
                parameter.add_(0.1 * torch.randn_like(parameter))
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        '{"source": "tiny-qwen", "arm": "E", "num_source_layers": 2, '
        '"mrope_section": [24, 20, 20], "visual_expert_state_dict_schema": "canonical_vlm_v1"}'
    )
    target = VisionDistillStudent(_qwen_config(2), teacher_dim=8, num_source_layers=2, arm="A")
    target.config.visual_expert = True
    target.config.visual_expert_ffn = False
    target.config.visual_expert_norm = False
    target.config.visual_expert_attention = True
    target.config.visual_expert_dual_ffn = False
    target.config.visual_expert_shared_down_projection = False
    target.config.visual_expert_write_before_read = False
    target.config.visual_expert_message_only = False
    target.config.visual_expert_layers = [0]
    target.config.vision_distill_transplant_mrope_section = [24, 20, 20]
    install_visual_experts(target.model, target.config)
    target.model.connector = torch.nn.Module()
    target.model.connector.projection_layer = target.patch_projection

    provenance = transplant_vision_distill_checkpoint(
        target, tmp_path, num_layers=2, expected_source="tiny-qwen"
    )

    lower, upper = (layer.state_dict() for layer in target.model.layers)
    source_lower, source_upper = (layer.state_dict() for layer in source.model.layers)
    assert set(lower) == set(source_lower)
    for name, tensor in lower.items():
        torch.testing.assert_close(tensor, source_lower[name], atol=0, rtol=0, msg=name)
    # Above the switch the shared (text) tensors arrive and the visual ones are dropped.
    assert set(upper) == {name for name in source_upper if ".proj_visual." not in name}
    for name, tensor in upper.items():
        torch.testing.assert_close(tensor, source_upper[name], atol=0, rtol=0, msg=name)
    for name in PROJECTIONS:
        key = f"self_attn.{name}.weight"
        assert not torch.equal(upper[key], source_upper[f"self_attn.{name}.proj_visual.weight"])
    assert provenance["visual_expert_layers"] == [0]
    assert target.config.vision_distill_transplant_visual_expert_layers == [0]


def test_arm_config_passes_load_time_validation(monkeypatch):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name="exp-campaign-n-midswitch")
    assert list(cfg.model.visual_expert.layers) == list(range(14))
    assert cfg.model.visual_expert.attention and not cfg.model.visual_expert.norm
    assert cfg.model.cross_modal_mask.mode == "image_encoder"
    assert list(cfg.model.cross_modal_mask.window) == [1, 28]
    sentinel = RuntimeError("validation passed")

    def stop(*_args, **_kwargs):
        raise sentinel

    monkeypatch.setattr("vlm.vlm.VLMProcessor.from_pretrained", stop, raising=False)
    monkeypatch.setattr("vlm.vlm.AutoConfig.from_pretrained", stop, raising=False)
    with pytest.raises(Exception) as excinfo:
        load_model(cfg.model, cfg.trainer)
    assert excinfo.value is sentinel, excinfo.value
