"""SMA-60's reader arms start where the experiment's anchor checks assume.

Each arm is N-dist with one text-to-image reader installed after the Stage-1 transplant
(experiments/2026-11-03-reader-variants). Before any update, R-CE, R-AVR, R-KVC and R-GAIN
must reproduce N-dist's forward, so their step-1 loss is SMA-58 N-dist's; R-SEP and R-TKV
must reproduce N-dist with text blind to the image, exactly equal to each other. Each
arm's write path must get gradient at step 0, every reader tensor must sit in the graph
(DDP) and in an optimizer group, and only the gains arm's scalars take their own LR.
"""

from typing import Any

import pytest
import torch
from test_source_routed_attention import HIDDEN, _config
from transformers.models.qwen3 import modeling_qwen3 as M

from vlm.models.modeling_vlm import (
    init_separate_image_readers,
    init_source_routed_attention,
    init_visual_experts_from_text,
    install_separate_image_readers,
    install_source_routed_attention,
    install_visual_experts,
)
from vlm.models.xmodal_mask import build_image_encoder_mask
from vlm.train.optimizer import configure_optimizers
from vlm.train.training_arguments import TrainingArguments

CONDITIONAL = {"source_routed_attention_mode": "conditional_image_reader"}
SEPARATE = {**CONDITIONAL, "source_conditional_separate_sources": True}
# The model-config attributes each arm sets on top of N-dist (vlm.py maps the Hydra keys
# that tests/test_campaign.py's SMA60_READERS checks onto these).
ARMS: dict[str, dict[str, Any]] = {
    "n-reader": CONDITIONAL,
    "n-reader-avr": {**CONDITIONAL, "source_conditional_query_gate": True},
    "n-reader-sep": SEPARATE,
    "n-reader-text-kv": {**SEPARATE, "source_conditional_text_kv_image_read": True},
    "n-reader-kv-copy": {"separate_image_reader": True},
    "n-reader-gains": {
        "separate_image_reader": True,
        "separate_image_reader_reuse_native_projections": True,
        "separate_image_reader_lr_multiplier": 10.0,
    },
}
# Arms whose text reads the image only through the zero-initialized reader at step 0.
BLIND = {"n-reader-sep", "n-reader-text-kv"}
# The tensor through which each reader first writes into text rows; it starts at zero.
WRITERS = {
    "n-reader": "conditional_image_o_proj.weight",
    "n-reader-avr": "conditional_image_o_proj.weight",
    "n-reader-sep": "conditional_image_o_proj.weight",
    "n-reader-text-kv": "conditional_image_o_proj.weight",
    "n-reader-kv-copy": "image_reader_o_proj.weight",
    "n-reader-gains": "image_reader_head_gain",
}
READER_TENSORS = ("conditional_image_", "image_reader_")
IMAGE_ROWS = 3


def _n_dist() -> Any:
    """Tiny ARM-E backbone whose visual Q/K/V/O differ from the text ones, as after
    the Stage-1 transplant (so text and visual K/V reads are distinguishable)."""
    torch.manual_seed(0)
    config = _config()
    model = M.Qwen3Model(config)
    install_visual_experts(model, config)
    init_visual_experts_from_text(model)
    with torch.no_grad():
        for layer in model.layers:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(layer.self_attn, name).proj_visual.weight.normal_(std=0.2)
    return model


def _arm(arm: str, base: Any) -> Any:
    """The arm on N-dist's weights, built in the production order: readers installed
    with the backbone, base weights loaded, then the fresh-build reader init."""
    torch.manual_seed(1)
    config = _config()
    for key, value in ARMS[arm].items():
        setattr(config, key, value)
    model = M.Qwen3Model(config)
    install_visual_experts(model, config)
    install_separate_image_readers(model, config)
    install_source_routed_attention(model, config)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing
    assert all(any(marker in key for marker in READER_TENSORS) for key in missing)
    init_separate_image_readers(model)
    init_source_routed_attention(model)
    return model


def _forward(model: Any, *, text_reads_image: bool = True) -> torch.Tensor:
    image = torch.zeros(2, 7, 1, dtype=torch.bool)
    image[:, :IMAGE_ROWS] = True
    for module in model._visual_routed_modules:
        module._visual_mask = image.float()
    for attention in getattr(model, "_cross_modal_value_adapter_modules", []):
        attention._cross_modal_value_image_mask = image
    blocks = torch.where(image.squeeze(-1), 0, -1)
    mask = build_image_encoder_mask(
        torch.ones_like(blocks, dtype=torch.bool), blocks, text_reads_image=text_reads_image
    )
    inputs = torch.randn(2, 7, HIDDEN, generator=torch.Generator().manual_seed(3))
    return model(inputs_embeds=inputs, attention_mask=mask, use_cache=False).last_hidden_state


@pytest.mark.parametrize("arm", ARMS)
def test_each_reader_starts_at_n_dist_or_at_text_blind_n_dist(arm):
    base = _n_dist().eval()
    model = _arm(arm, base).eval()
    with torch.no_grad():
        actual = _forward(model)
        expected = _forward(base, text_reads_image=arm not in BLIND)
        native = _forward(base)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    # Every arm builds the image rows as N-dist does (the conditional reader's widened
    # values round its one softmax slightly differently); only text reading moves.
    torch.testing.assert_close(actual[:, :IMAGE_ROWS], native[:, :IMAGE_ROWS], rtol=1e-5, atol=1e-5)
    if arm in BLIND:
        assert (actual[:, IMAGE_ROWS:] - native[:, IMAGE_ROWS:]).abs().max() > 1e-3


def test_separate_and_text_kv_readers_share_their_step_zero_exactly():
    # R-TKV's anchor is R-SEP: the same function until the reader W_O moves, after which
    # only the K/V basis of the image read differs.
    base = _n_dist().eval()
    separate, text_kv = _arm("n-reader-sep", base).eval(), _arm("n-reader-text-kv", base).eval()
    with torch.no_grad():
        torch.testing.assert_close(_forward(separate), _forward(text_kv), rtol=0, atol=0)
        for a, b in zip(separate.layers, text_kv.layers, strict=True):
            weight = torch.randn_like(a.self_attn.conditional_image_o_proj.weight) * 0.05
            a.self_attn.conditional_image_o_proj.weight.copy_(weight)
            b.self_attn.conditional_image_o_proj.weight.copy_(weight)
        moved = _forward(separate), _forward(text_kv)
    torch.testing.assert_close(moved[0][:, :IMAGE_ROWS], moved[1][:, :IMAGE_ROWS], rtol=0, atol=0)
    assert (moved[0][:, IMAGE_ROWS:] - moved[1][:, IMAGE_ROWS:]).abs().max() > 1e-4


@pytest.mark.parametrize("arm", ARMS)
def test_each_reader_writes_from_step_zero_and_stays_in_the_graph(arm):
    model = _arm(arm, _n_dist()).train()
    _forward(model)[:, IMAGE_ROWS:].square().mean().backward()
    readers = {
        name: parameter
        for name, parameter in model.named_parameters()
        if any(marker in name for marker in READER_TENSORS)
    }
    assert readers
    for name, parameter in readers.items():
        assert parameter.grad is not None, name
    writers = [p for name, p in readers.items() if name.endswith(WRITERS[arm])]
    assert len(writers) == len(model.layers)
    assert all(p.grad.abs().sum() > 0 for p in writers)


@pytest.mark.parametrize("arm", ARMS)
def test_reader_tensors_train_at_the_lm_lr_except_the_gains(arm, tmp_path):
    model = _arm(arm, _n_dist())
    args = TrainingArguments(
        output_dir=str(tmp_path), learning_rate=2e-5, language_model_lr=2e-5, report_to=[]
    )
    groups = configure_optimizers(model, args)
    lr = {id(p): group["lr"] for group in groups for p in group["params"]}
    # configure_optimizers drops groups it has no mapping for; every tensor must be stepped.
    assert set(lr) == {id(p) for p in model.parameters()}
    for name, parameter in model.named_parameters():
        gains = arm == "n-reader-gains" and name.endswith("image_reader_head_gain")
        assert lr[id(parameter)] == pytest.approx(2e-4 if gains else 2e-5), name
