"""Behavior-preservation + truthful-labeling guards for the S1/S2 unfreeze
recipes and the visual-expert logging group (train/set_trainable.py).

The three unfreeze flags (train_vision_model / train_language_model /
train_connector) govern ONLY the base transformer trunk. The per-layer visual
experts (FFN mlp_visual / norm norm_visual / attention proj_visual + their
sigmoid gates) are substring-named inside the decoder layers, so they cannot be
prefix-grouped; they are force-trained in set_trainable_params regardless of
train_language_model and are now counted under their own `visual_expert` logging
group instead of hiding inside `language_model`. Experts nested inside an
external vision tower are the exception: they obey train_vision_model.

These tests prove the regrouping is byte-identical in trainability (no behavior
change) for BOTH the pretrain (S1) and finetune (S2) recipes, and guard the
truthful label (visual_expert trainable, language_model frozen under S1).
"""

import types
from collections import defaultdict
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from transformers import AutoConfig

import vlm
import vlm.train.optimizer as opt_mod
import vlm.train.set_trainable as st
from vlm.models import get_dynamic_vlm
from vlm.models.modeling_vlm import (
    init_cross_modal_logit_adapters,
    init_cross_modal_value_adapters,
    init_cross_modal_value_gates,
    init_edge_read_adapters,
    init_separate_image_readers,
    init_text_query_lora,
    init_visual_experts_from_text,
    init_visual_lora,
    install_cross_modal_value_adapters,
    install_edge_read_adapters,
    install_separate_image_readers,
    install_text_query_lora,
    install_visual_lora,
    is_visual_expert_param,
)
from vlm.train.optimizer import configure_optimizers

UNFREEZE_DIR = Path(vlm.__file__).parent / "config" / "trainer" / "unfreeze"

BASE_LM = "Qwen/Qwen3-0.6B"
_VISION_DIALS = {"patch_size": 4, "pooling_kernel_size": 1, "max_soft_tokens": 16}
_PATCH_DIM = (4 * 1) ** 2 * 3  # 48


def _build_tiny_vlm():
    """A tiny CPU encoder-free VLM with the FFN + norm visual experts wired from
    config -- enough structure (per-layer visual experts, connector, text trunk)
    to exercise set_trainable_params end to end. Mirrors the builder in
    tests/test_visual_experts.py but is kept self-contained here so this module
    needs no sibling-test import."""
    base_cfg = AutoConfig.from_pretrained(BASE_LM)
    base_cfg.hidden_size = 32
    base_cfg.intermediate_size = 64
    base_cfg.num_hidden_layers = 2
    base_cfg.layer_types = ["full_attention"] * 2
    base_cfg.num_attention_heads = 4
    base_cfg.num_key_value_heads = 2
    base_cfg.head_dim = 8
    base_cfg.max_position_embeddings = 512

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    config = VLMConfig(
        hf_name=BASE_LM,
        vision_config={**_VISION_DIALS, "hf_name": None, "hidden_size": _PATCH_DIM},
        connector_config={
            "name": "raw_patch",
            "type": "raw_patch",
            "mm_embed_dim": 32,
            "mm_posemb_size": _VISION_DIALS["max_soft_tokens"],
        },
        audio_config=None,
        **base_cfg.to_dict(),
        image_token="<image>",
        image_token_index=-200,
        audio_token="<audio>",
        audio_token_index=-201,
        ignore_index=-100,
        max_seq_length=512,
        padding_side="left",
        use_start_end_tokens=False,
        image_start_token="<im_start>",
        image_end_token="<im_end>",
        conversation_version="qwen_2_5",
        # the FFN + norm visual experts (init-from-text, ungated)
        visual_expert=True,
        visual_expert_ffn=True,
        visual_expert_norm=True,
        visual_expert_attention=False,
        visual_expert_gate=False,
        visual_expert_layers=None,
        visual_expert_init_from_text=True,
    )
    torch.manual_seed(0)
    model = VLMForCausalLM(config)
    init_visual_experts_from_text(model.model)
    model.eval()
    return model


def _load_unfreeze(name: str):
    """Load the real shipped unfreeze recipe (ties these tests to the actual
    config files, so a flag flip there is caught here)."""
    return OmegaConf.load(UNFREEZE_DIR / f"{name}.yaml")


def _old_group_params_by_prefix(model):
    """Faithful copy of group_params_by_prefix as it was BEFORE the
    `visual_expert` special-case was added -- i.e. visual experts fall through
    to "language_model". Used to snapshot the pre-change trainability so the
    regrouping can be proven behavior-identical. set_trainable_params itself is
    unchanged; only the grouping it consults differs."""
    component_prefixes = {
        "vision_model": ["model.vision_model", "model.vision_tower", "vision_tower"],
        "language_model": [],
        "connector": ["model.connector", "model.audio_connector", "connector"],
        "lm_head": ["lm_head"],
        "visual_aux_head": ["visual_aux_head"],
        "generation": ["gen_x_head", "gen_t_embed", "gen_patch_embed"],
        "learnable_query": ["learnable_query"],
        "visual_distill_head": ["visual_distill_head"],
    }
    grouped_params = defaultdict(list)
    for name, param in model.named_parameters():
        assigned = False
        for component, prefixes in component_prefixes.items():
            if any(name.startswith(prefix) for prefix in prefixes):
                grouped_params[component].append((name, param))
                assigned = True
                break
        if not assigned and not any(
            name.startswith(prefix)
            for prefixes in [component_prefixes["vision_model"], component_prefixes["connector"]]
            for prefix in prefixes
        ):
            grouped_params["language_model"].append((name, param))
    return grouped_params


def _snapshot(model):
    return {n: p.requires_grad for n, p in model.named_parameters()}


@pytest.mark.parametrize("recipe", ["pretrain", "finetune"])
def test_trainable_set_unchanged_by_regrouping(recipe, monkeypatch):
    """The exact {name: requires_grad} set must be identical with the new
    `visual_expert` grouping and the old grouping, for BOTH recipes -- proving
    the regrouping is a pure relabeling with zero trainability change."""
    cfg = _load_unfreeze(recipe)
    model = _build_tiny_vlm()

    # NEW grouping (the code under test): visual experts get their own group.
    st.set_trainable_params(model, cfg)
    new_snapshot = _snapshot(model)
    assert any(is_visual_expert_param(n) for n in new_snapshot), "test model has no visual experts"

    # OLD grouping: visual experts fall through to "language_model".
    # set_trainable_params resets all requires_grad each call, so this fully
    # recomputes the trainable set from scratch with the pre-change grouping.
    monkeypatch.setattr(st, "group_params_by_prefix", _old_group_params_by_prefix)
    st.set_trainable_params(model, cfg)
    old_snapshot = _snapshot(model)

    assert new_snapshot.keys() == old_snapshot.keys()
    diffs = {k for k in new_snapshot if new_snapshot[k] != old_snapshot[k]}
    assert not diffs, f"regrouping changed trainability under {recipe} recipe: {diffs}"

    # And the visual experts ARE trained under both recipes (force-on).
    assert all(new_snapshot[n] for n in new_snapshot if is_visual_expert_param(n)), (
        "visual experts must be force-trained in every recipe"
    )


def test_frozen_external_vision_tower_keeps_nested_armc_experts_frozen():
    model = _build_tiny_vlm()
    tower = torch.nn.Module()
    tower.mlp_visual = torch.nn.Linear(32, 32, bias=False)
    model.model.vision_model = tower
    cfg = types.SimpleNamespace(
        train_vision_model=False,
        train_language_model=True,
        train_connector=True,
    )

    st.set_trainable_params(model, cfg)

    assert is_visual_expert_param("model.vision_model.mlp_visual.weight")
    assert not model.model.vision_model.mlp_visual.weight.requires_grad
    assert all(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if is_visual_expert_param(name) and not name.startswith("model.vision_model.")
    )


def test_external_tower_visual_expert_uses_visual_encoder_optimizer_group():
    model = _build_tiny_vlm()
    tower = torch.nn.Module()
    tower.mlp_visual = torch.nn.Linear(32, 32, bias=False)
    model.model.vision_model = tower
    cfg = types.SimpleNamespace(
        train_vision_model=True,
        train_language_model=True,
        train_connector=True,
    )

    st.set_trainable_params(model, cfg)
    grouped = st.group_params_by_prefix(model)
    tower_name = "model.vision_model.mlp_visual.weight"
    assert tower_name in {name for name, _ in grouped["vision_model"]}
    assert tower_name not in {name for name, _ in grouped["visual_expert"]}

    assignment = _opt_assignment(model, _trainer_config())
    assert assignment[tower_name][0] == _trainer_config().visual_encoder_lr
    assert all(
        assignment[name][0] == _trainer_config().language_model_lr
        for name in assignment
        if is_visual_expert_param(name) and not name.startswith("model.vision_model.")
    )


def _trainer_config():
    """A trainer config with a DISTINCT lr/wd per bucket, so each param's
    optimizer assignment is identifiable (and the LM bucket is distinguishable
    from the connector bucket)."""
    return types.SimpleNamespace(
        visual_encoder_lr=1.0,
        visual_encoder_wd=0.01,
        language_model_lr=2.0,
        language_model_wd=0.02,
        connector_lr=3.0,
        connector_wd=0.03,
        visual_aux_head_lr=None,
        visual_aux_head_wd=None,
        cross_modal_value_gate_lr=4.0,
        cross_modal_logit_lr=5.0,
        learning_rate=9.0,
        # Grouping tests compare lr/wd buckets; RMSNorm zero-decay splitting is
        # covered separately and would only re-split the same buckets here.
        exclude_rmsnorm_from_weight_decay=False,
    )


def _opt_assignment(model, trainer_config):
    """{param_name: (lr, weight_decay)} for every param the optimizer will step.
    A param missing from this map is one configure_optimizers silently dropped
    (trainable but never stepped)."""
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for group in configure_optimizers(model, trainer_config):
        for param in group["params"]:
            out[id_to_name[id(param)]] = (group["lr"], group["weight_decay"])
    return out


@pytest.mark.parametrize("recipe", ["pretrain", "finetune"])
def test_optimizer_assignment_unchanged_by_regrouping(recipe, monkeypatch):
    """configure_optimizers SILENTLY DROPS any param group it doesn't map, so
    the regrouping must (a) keep every visual-expert param in the optimizer at
    the LM lr/wd and (b) produce a byte-identical {param: (lr, wd)} assignment
    vs the old grouping -- guarding the trainable-but-never-stepped trap."""
    tc = _trainer_config()
    model = _build_tiny_vlm()

    # NEW grouping + the new visual_expert -> "model" mapping.
    st.set_trainable_params(model, _load_unfreeze(recipe))
    new = _opt_assignment(model, tc)

    expert_assign = {n: lrwd for n, lrwd in new.items() if is_visual_expert_param(n)}
    assert expert_assign, "visual experts missing from the optimizer (silently dropped!)"
    assert all(lr == tc.language_model_lr for (lr, _wd) in expert_assign.values()), (
        "visual experts must train at the LM lr (the 'model' bucket)"
    )

    # OLD grouping (experts fall into "language_model", also -> "model"). Patch
    # the name in BOTH modules: set_trainable_params and configure_optimizers
    # each hold their own binding.
    monkeypatch.setattr(st, "group_params_by_prefix", _old_group_params_by_prefix)
    monkeypatch.setattr(opt_mod, "group_params_by_prefix", _old_group_params_by_prefix)
    st.set_trainable_params(model, _load_unfreeze(recipe))
    old = _opt_assignment(model, tc)

    diffs = {k: (new.get(k), old.get(k)) for k in set(new) | set(old) if new.get(k) != old.get(k)}
    assert not diffs, f"optimizer assignment changed under {recipe} recipe: {diffs}"


def test_pretrain_breakdown_labels_visual_expert_not_language_model():
    """Misleading-label regression guard: under the S1 (connector-only) recipe
    the force-trained visual experts must be reported under their own
    `visual_expert` group as trainable, and `language_model` (the text trunk)
    must read frozen -- NOT "language_model: ...B trainable"."""
    cfg = _load_unfreeze("pretrain")
    assert cfg.train_language_model is False, "S1 recipe must freeze the text trunk"
    model = _build_tiny_vlm()

    stats = st.set_trainable_params(model, cfg)
    comps = stats["components"]

    # visual_expert: present and fully trained (force-on under a frozen LM).
    assert "visual_expert" in comps, "visual experts must have their own logging group"
    ve_trainable, ve_total = comps["visual_expert"][""]
    assert ve_total > 0, "test model should have visual-expert params"
    assert ve_trainable == ve_total, "all visual-expert params are force-trained in S1"

    # language_model: the text trunk is present but frozen (the truthful label).
    lm_trainable, lm_total = comps["language_model"][""]
    assert lm_total > 0, "text trunk should still be a non-empty group"
    assert lm_trainable == 0, "text trunk must read frozen under the S1 recipe"


def test_pretrain_force_trains_visual_prefix_while_text_trunk_is_frozen():
    """A native visual-prefix is Stage-1 visual capacity, not frozen LM state."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.connector = torch.nn.Linear(4, 8)
    model.model.visual_prefix = torch.nn.Sequential(torch.nn.Linear(8, 8))
    model.model.layers = torch.nn.Sequential(torch.nn.Linear(8, 8))
    model.config = types.SimpleNamespace(use_start_end_tokens=False)

    stats = st.set_trainable_params(model, _load_unfreeze("pretrain"))

    prefix = stats["components"]["visual_prefix"][""]
    language = stats["components"]["language_model"][""]
    assert prefix[0] == prefix[1] > 0
    assert language[0] == 0 < language[1]


def test_caption_retention_boundaries_freeze_readout_and_only_visual_ffn():
    model = _build_tiny_vlm()
    model.continued_distill_projection = torch.nn.Linear(32, 8)
    model.continued_distill_norm = torch.nn.RMSNorm(32)
    model.config.vision_distill_freeze_visual_ffn = True

    stats = st.set_trainable_params(model, _load_unfreeze("finetune"))

    params = dict(model.named_parameters())
    projection = [
        parameter
        for name, parameter in params.items()
        if name.startswith("continued_distill_projection.")
    ]
    readout_norm = [
        parameter
        for name, parameter in params.items()
        if name.startswith("continued_distill_norm.")
    ]
    visual_ffn = [parameter for name, parameter in params.items() if ".mlp_visual." in name]
    visual_norm = [parameter for name, parameter in params.items() if ".norm_visual." in name]
    assert projection and not any(parameter.requires_grad for parameter in projection)
    assert readout_norm and not any(parameter.requires_grad for parameter in readout_norm)
    assert visual_ffn and not any(parameter.requires_grad for parameter in visual_ffn)
    assert visual_norm and all(parameter.requires_grad for parameter in visual_norm)
    assert stats["components"]["continued_distill_readout"][""][0] == 0


def test_visual_alignment_only_trains_complete_visual_writer_exclusively():
    model = _build_tiny_vlm()
    model.continued_distill_projection = torch.nn.Linear(32, 8)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    stats = st.apply_visual_alignment_only(model)

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    connector = {name for name, _ in st.group_params_by_prefix(model)["connector"]}
    visual_ffn = {name for name, _ in model.named_parameters() if ".mlp_visual." in name}
    visual_norm = {name for name, _ in model.named_parameters() if ".norm_visual." in name}
    assert connector
    assert visual_ffn
    assert visual_norm
    assert trainable == connector | visual_ffn | visual_norm

    assert not any(".self_attn." in name for name in trainable)
    assert not any("continued_distill_projection" in name for name in trainable)
    assert not any("embed_tokens" in name or name.startswith("lm_head.") for name in trainable)

    components = stats["components"]
    assert components["connector"][""][0] == components["connector"][""][1] > 0
    assert components["visual_expert"][""][0] == components["visual_expert"][""][1] > 0

    optimized = set(_opt_assignment(model, _trainer_config()))
    assert optimized == trainable


def test_visual_alignment_depth_split_preserves_connector_and_lower_layers():
    model = _build_tiny_vlm()

    stats = st.apply_visual_alignment_only(model, preserve_layers=1)

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    expected = {
        name
        for name, _ in model.model.layers[1].mlp.mlp_visual.named_parameters(
            prefix="model.layers.1.mlp.mlp_visual"
        )
    }
    expected.update(
        name
        for norm_name in ("input_layernorm", "post_attention_layernorm")
        for name, _ in getattr(model.model.layers[1], norm_name).norm_visual.named_parameters(
            prefix=f"model.layers.1.{norm_name}.norm_visual"
        )
    )
    assert trainable == expected
    assert stats["components"]["connector"][""][0] == 0
    assert not any(name.startswith("model.layers.0.") for name in trainable)


@pytest.mark.parametrize("preserve_layers", [-1, 2])
def test_visual_alignment_depth_split_rejects_invalid_boundary(preserve_layers):
    with pytest.raises(ValueError, match="visual_alignment_preserve_layers"):
        st.apply_visual_alignment_only(_build_tiny_vlm(), preserve_layers=preserve_layers)


def test_visual_residual_bridge_only_rejects_missing_module():
    with pytest.raises(ValueError, match="requires an installed bridge"):
        st.apply_visual_residual_bridge_only(_build_tiny_vlm())


def test_visual_lora_only_freezes_everything_except_selected_adapters():
    model = _build_tiny_vlm()
    model.config.visual_expert_lora = True
    model.config.visual_lora_rank = 4
    model.config.visual_lora_alpha = 8
    model.config.visual_lora_targets = ["k_proj", "v_proj"]
    model.config.visual_lora_layers = [1]
    install_visual_lora(model.model, model.config)
    init_visual_lora(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_visual_lora_only(model)

    adapters = [
        module
        for module in model.model.modules()
        if getattr(module, "_visual_lora_installed", False)
    ]
    assert len(adapters) == 2
    intended = {
        id(parameter)
        for module in adapters
        for projection in (module.lora_A, module.lora_B)
        for parameter in projection.parameters()
    }
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    expected_count = sum(
        parameter.numel()
        for module in adapters
        for projection in (module.lora_A, module.lora_B)
        for parameter in projection.parameters()
    )
    assert sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    ) == (expected_count)
    assert not getattr(model.model.layers[0].self_attn.k_proj, "_visual_lora_installed", False)


def test_text_query_lora_only_freezes_everything_except_all_layer_q_adapters():
    model = _build_tiny_vlm()
    model.config.text_query_lora = True
    model.config.text_query_lora_rank = 4
    model.config.text_query_lora_alpha = 4
    install_text_query_lora(model.model, model.config)
    init_text_query_lora(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_text_query_lora_only(model)

    adapters = model.model._text_query_lora_modules
    assert len(adapters) == len(model.model.layers)
    intended = {
        id(parameter)
        for module in adapters
        for projection in (module.text_lora_A, module.text_lora_B)
        for parameter in projection.parameters()
    }
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    assert all(torch.count_nonzero(module.text_lora_B.weight) == 0 for module in adapters)
    assert not any(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if ".text_lora_" not in name
    )


def test_cross_modal_value_adapter_only_freezes_everything_else():
    model = _build_tiny_vlm()
    model.config.cross_modal_value_adapter = True
    model.config.cross_modal_value_adapter_rank = 4
    model.config.cross_modal_value_adapter_alpha = 4
    model.config.cross_modal_value_query_conditioned = True
    model.config.cross_modal_value_gate = True
    model.config.cross_modal_logit_adapter = True
    model.config.cross_modal_logit_rank = 4
    model.config.cross_modal_logit_alpha = 4
    install_cross_modal_value_adapters(model.model, model.config)
    init_cross_modal_value_adapters(model.model)
    init_cross_modal_value_gates(model.model)
    init_cross_modal_logit_adapters(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_cross_modal_value_adapter_only(model)

    adapters = model.model._cross_modal_value_adapter_modules
    assert len(adapters) == len(model.model.layers)
    intended = {
        id(parameter)
        for module in adapters
        for projection in (module.cross_modal_value_A, module.cross_modal_value_B)
        for parameter in projection.parameters()
    }
    intended.update(
        id(parameter)
        for module in adapters
        for parameter in module.cross_modal_value_query.parameters()
    )
    intended.update(id(module.cross_modal_value_log_gate) for module in adapters)
    intended.update(
        id(parameter)
        for module in adapters
        for parameter in (module.cross_modal_logit_q, module.cross_modal_logit_k)
    )
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    expected_count = len(adapters) * (
        3 * 4 * model.config.hidden_size  # value A/B + query decoder
        + 1  # scalar gate
        + 2 * 4 * model.config.hidden_size  # logit Q/K factors
    )
    assert sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    ) == (expected_count)

    assignment = _opt_assignment(model, _trainer_config())
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert name not in assignment
        elif name.endswith("cross_modal_value_log_gate"):
            assert assignment[name] == (4.0, 0.0)
        elif name.endswith(("cross_modal_logit_q", "cross_modal_logit_k")):
            assert assignment[name] == (5.0, 0.0)
        else:
            assert assignment[name][0] == 2.0


def test_cross_modal_logit_adapter_only_freezes_existing_value_readout_and_gates():
    model = _build_tiny_vlm()
    model.config.cross_modal_value_adapter = True
    model.config.cross_modal_value_adapter_rank = 4
    model.config.cross_modal_value_adapter_alpha = 4
    model.config.cross_modal_value_gate = True
    model.config.cross_modal_logit_adapter = True
    model.config.cross_modal_logit_rank = 4
    model.config.cross_modal_logit_alpha = 4
    model.config.cross_modal_logit_headwise = True
    install_cross_modal_value_adapters(model.model, model.config)
    init_cross_modal_value_adapters(model.model)
    init_cross_modal_value_gates(model.model)
    init_cross_modal_logit_adapters(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_cross_modal_value_adapter_only(model, logit_only=True)

    adapters = model.model._cross_modal_value_adapter_modules
    intended = {
        id(parameter)
        for module in adapters
        for parameter in (module.cross_modal_logit_q, module.cross_modal_logit_k)
    }
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    assert all(
        not parameter.requires_grad
        for module in adapters
        for projection in (module.cross_modal_value_A, module.cross_modal_value_B)
        for parameter in projection.parameters()
    )
    assert all(not module.cross_modal_value_log_gate.requires_grad for module in adapters)


def test_cross_modal_value_map_only_freezes_fitted_logit_selector():
    model = _build_tiny_vlm()
    model.config.cross_modal_value_adapter = True
    model.config.cross_modal_value_adapter_rank = 4
    model.config.cross_modal_value_adapter_alpha = 4
    model.config.cross_modal_value_gate = True
    model.config.cross_modal_logit_adapter = True
    model.config.cross_modal_logit_rank = 4
    model.config.cross_modal_logit_alpha = 4
    install_cross_modal_value_adapters(model.model, model.config)
    init_cross_modal_value_adapters(model.model)
    init_cross_modal_value_gates(model.model)
    init_cross_modal_logit_adapters(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_cross_modal_value_adapter_only(model, value_map_only=True)

    adapters = model.model._cross_modal_value_adapter_modules
    intended = {
        id(parameter)
        for module in adapters
        for projection in (module.cross_modal_value_A, module.cross_modal_value_B)
        for parameter in projection.parameters()
    }
    intended.update(id(module.cross_modal_value_log_gate) for module in adapters)
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    assert all(
        not parameter.requires_grad
        for module in adapters
        for parameter in (module.cross_modal_logit_q, module.cross_modal_logit_k)
    )


def test_cross_modal_correction_only_preserves_fitted_interface():
    model = _build_tiny_vlm()
    model.config.cross_modal_value_adapter = True
    model.config.cross_modal_value_adapter_rank = 4
    model.config.cross_modal_value_adapter_alpha = 4
    model.config.cross_modal_value_gate = True
    model.config.cross_modal_logit_adapter = True
    model.config.cross_modal_logit_rank = 4
    model.config.cross_modal_logit_alpha = 4
    model.config.cross_modal_correction_adapter = True
    model.config.cross_modal_correction_rank = 2
    model.config.cross_modal_correction_alpha = 2
    install_cross_modal_value_adapters(model.model, model.config)
    from vlm.models.modeling_vlm import init_cross_modal_correction_adapters

    init_cross_modal_value_adapters(model.model)
    init_cross_modal_value_gates(model.model)
    init_cross_modal_logit_adapters(model.model)
    init_cross_modal_correction_adapters(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_cross_modal_value_adapter_only(model, correction_only=True)

    adapters = model.model._cross_modal_value_adapter_modules
    intended = {
        id(parameter)
        for module in adapters
        for projection in (module.cross_modal_correction_A, module.cross_modal_correction_B)
        for parameter in projection.parameters()
    }
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    assert sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    ) == (len(adapters) * 2 * 2 * model.config.hidden_size)


def test_edge_read_adapter_only_freezes_writer_and_enters_optimizer():
    model = _build_tiny_vlm()
    model.config.edge_read_adapter = True
    model.config.edge_read_adapter_rank = 4
    install_edge_read_adapters(model.model, model.config)
    init_edge_read_adapters(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_edge_read_adapter_only(model)

    adapters = model.model._edge_read_adapter_modules
    intended = {
        id(parameter)
        for attention in adapters
        for projection in (attention.edge_read_A, attention.edge_read_B)
        for parameter in projection.parameters()
    }
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    hidden = int(model.config.hidden_size)
    expected = len(adapters) * (2 * hidden * 4 + hidden + 4)
    assert sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    ) == (expected)
    assignment = _opt_assignment(model, _trainer_config())
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == set(
        assignment
    )
    assert all(assignment[name][0] == 2.0 for name in assignment)


def test_separate_image_reader_only_freezes_everything_else_and_enters_optimizer():
    model = _build_tiny_vlm()
    model.config.separate_image_reader = True
    install_separate_image_readers(model.model, model.config)
    init_separate_image_readers(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_separate_image_reader_only(model)

    readers = model.model._separate_image_reader_modules
    intended = {
        id(parameter)
        for attention in readers
        for module in (
            attention.image_reader_norm,
            attention.image_reader_k_proj,
            attention.image_reader_v_proj,
            attention.image_reader_k_norm,
            attention.image_reader_o_proj,
        )
        for parameter in module.parameters()
    }
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    assignment = _opt_assignment(model, _trainer_config())
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == set(
        assignment
    )
    assert all(assignment[name][0] == 2.0 for name in assignment)


def test_shared_projection_image_reader_only_trains_head_gains():
    model = _build_tiny_vlm()
    model.config.separate_image_reader = True
    model.config.separate_image_reader_reuse_native_projections = True
    install_separate_image_readers(model.model, model.config)
    init_separate_image_readers(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_separate_image_reader_only(model)

    expected = {
        id(attention.image_reader_head_gain)
        for attention in model.model._separate_image_reader_modules
    }
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == expected
    assignment = _opt_assignment(model, _trainer_config())
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == set(
        assignment
    )
    assert all(assignment[name][0] == 2.0 for name in assignment)


def test_attention_interface_only_trains_exactly_shared_qkvo() -> None:
    model = _build_tiny_vlm()
    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_attention_interface_only(model)

    intended = {
        id(parameter)
        for layer in model.model.layers
        for projection in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
        )
        for parameter in projection.parameters()
    }
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == intended
    assert all(
        not parameter.requires_grad
        for layer in model.model.layers
        for name, parameter in layer.named_parameters()
        if not name.startswith("self_attn.")
    )


def test_attention_interface_can_coadapt_existing_visual_ffns() -> None:
    model = _build_tiny_vlm()
    st.apply_attention_interface_only(model, train_visual_ffn=True)

    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert trainable_names
    assert all(
        any(
            marker in name
            for marker in (
                ".self_attn.q_proj.",
                ".self_attn.k_proj.",
                ".self_attn.v_proj.",
                ".self_attn.o_proj.",
                ".mlp.mlp_visual.",
            )
        )
        for name in trainable_names
    )
    assert any(".mlp.mlp_visual." in name for name in trainable_names)


def test_freeze_shared_attention_preserves_every_other_full_vlm_parameter() -> None:
    model = _build_tiny_vlm()
    st.set_trainable_params(model, _load_unfreeze("finetune"))
    before = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    shared_attention = {name for name in before if ".self_attn." in name}
    assert shared_attention

    stats = st.apply_freeze_shared_attention(model)

    after = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert after == before - shared_attention
    assert any(".mlp.mlp_visual." in name for name in after)
    assert any(".mlp." in name and ".mlp_visual." not in name for name in after)
    assert any(name.startswith("model.connector.") for name in after)
    assert not any(".self_attn." in name for name in after)
    assert stats["total"][""][0] == sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    assert set(_opt_assignment(model, _trainer_config())) == after


@pytest.mark.parametrize(
    ("reuse_kv", "reuse_o", "owned"),
    [
        (True, False, ("image_reader_o_proj",)),
        (
            False,
            True,
            (
                "image_reader_norm",
                "image_reader_k_proj",
                "image_reader_v_proj",
                "image_reader_k_norm",
                "image_reader_head_gain",
            ),
        ),
    ],
)
def test_factorized_image_reader_only_trains_owned_reader_tensors(reuse_kv, reuse_o, owned):
    model = _build_tiny_vlm()
    model.config.separate_image_reader = True
    model.config.separate_image_reader_reuse_native_kv = reuse_kv
    model.config.separate_image_reader_reuse_native_o = reuse_o
    install_separate_image_readers(model.model, model.config)
    init_separate_image_readers(model.model)

    st.set_trainable_params(model, _load_unfreeze("finetune"))
    st.apply_separate_image_reader_only(model)

    expected = set()
    for attention in model.model._separate_image_reader_modules:
        for name in owned:
            item = getattr(attention, name)
            items = [item] if isinstance(item, torch.nn.Parameter) else item.parameters()
            expected.update(id(parameter) for parameter in items)
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert actual == expected
