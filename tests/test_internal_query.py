"""Persistent query memory must not leak caption text or bypass the bottleneck."""

from types import SimpleNamespace

import pytest
import torch
from test_source_routed_attention import _config, _set_masks
from transformers import DynamicCache
from transformers.models.qwen3 import modeling_qwen3 as M

from vlm.models.modeling_vlm import (
    init_source_routed_attention,
    init_visual_experts_from_text,
    install_source_routed_attention,
    install_visual_experts,
    install_xmodal_masks,
)
from vlm.models.xmodal_mask import build_internal_query_mask


def test_query_mask_two_images_and_padding():
    # pad, image0 x2, query0 x2, text, image1, query1, text, future text
    image = torch.tensor([[-1, 0, 0, -1, -1, -1, 1, -1, -1, -1]])
    query = torch.tensor([[-1, -1, -1, 0, 0, -1, -1, 1, -1, -1]])
    keep = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    mask = build_internal_query_mask(keep, image, query)[0, 0]
    assert set(mask[1].nonzero().flatten().tolist()) == {1, 2}
    assert set(mask[3].nonzero().flatten().tolist()) == {1, 2, 3, 4}
    assert set(mask[7].nonzero().flatten().tolist()) == {6, 7}
    assert set(mask[5].nonzero().flatten().tolist()) == {3, 4, 5}
    assert set(mask[8].nonzero().flatten().tolist()) == {3, 4, 5, 7, 8}


@pytest.mark.parametrize("reuse_text_o", [False, True])
def test_query_memory_cache_causality_and_gradient(reuse_text_o):
    torch.manual_seed(71)
    config = _config(layers=3)
    config.cross_modal_mask_mode = "internal_query"
    config.source_routed_attention_mode = "conditional_image_reader"
    config.source_conditional_separate_sources = True
    config.source_conditional_reuse_text_o = reuse_text_o
    model = M.Qwen3Model(config)
    install_visual_experts(model, config)
    init_visual_experts_from_text(model)
    install_source_routed_attention(model, config)
    init_source_routed_attention(model)
    if not reuse_text_o:
        with torch.no_grad():
            for layer in model.layers:
                layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.07)
    model.eval()
    inputs = torch.randn(1, 8, config.hidden_size, requires_grad=True)
    image = torch.tensor([[0, 0, 0, -1, -1, -1, -1, -1]])
    query = torch.tensor([[-1, -1, -1, 0, 0, -1, -1, -1]])
    owner = SimpleNamespace(config=config, model=model)

    def run(x, blocks=image, queries=query, cache=None):
        if cache is None or cache.get_seq_length() == 0:
            _set_masks(model, blocks.ge(0).unsqueeze(-1))
            mask = install_xmodal_masks(owner, torch.ones_like(blocks), blocks, None, queries)
        else:
            _set_masks(model, None)
            mask = torch.ones(1, cache.get_seq_length() + x.shape[1], dtype=torch.long)
        return model(
            inputs_embeds=x, attention_mask=mask, past_key_values=cache, use_cache=cache is not None
        ).last_hidden_state

    full = run(inputs)
    # Final caption supervision reaches both learned slots and image values.
    full[:, -1, 0].backward()
    assert inputs.grad[:, 3:5].abs().sum() > 0
    assert inputs.grad[:, :3].abs().sum() > 0
    altered = inputs.detach().clone()
    altered[:, 5:] = torch.randn_like(altered[:, 5:]) * 3
    changed = run(altered)
    torch.testing.assert_close(changed[:, :5], full.detach()[:, :5], rtol=0, atol=0)
    with torch.no_grad():
        cache = DynamicCache(config=config)
        prefix = run(inputs[:, :6], image[:, :6], query[:, :6], cache)
        torch.testing.assert_close(prefix, full[:, :6], atol=1e-5, rtol=1e-5)
        # Reader O is prefix-only; any call in cached decode is a regression.
        handles = []

        def fail_decode(*_):
            raise AssertionError("reader O executed during cached text decode")

        if not reuse_text_o:
            handles = [
                layer.self_attn.conditional_image_o_proj.register_forward_pre_hook(fail_decode)
                for layer in model.layers
            ]
        try:
            for pos in (6, 7):
                actual = run(inputs[:, pos : pos + 1], cache=cache)
                torch.testing.assert_close(actual, full[:, pos : pos + 1], atol=1e-5, rtol=1e-5)
        finally:
            for handle in handles:
                handle.remove()

    # Remove the sole image->query message, then perturb pixels: text must be invariant.
    base = run(inputs.detach())
    for layer in model.layers:
        layer.self_attn._xmodal_mask[:, :, 3:5, :3] = False
    _set_masks(model, image.ge(0).unsqueeze(-1))

    def blocked(x):
        return model(
            inputs_embeds=x, attention_mask=torch.ones(1, 8), use_cache=False
        ).last_hidden_state

    blind = blocked(inputs.detach())
    altered = inputs.detach().clone()
    altered[:, :3] = torch.randn_like(altered[:, :3]) * 4
    torch.testing.assert_close(blocked(altered)[:, 5:], blind[:, 5:], rtol=0, atol=0)
    assert not torch.allclose(base[:, 5:], blind[:, 5:])


def test_query_budget_preserves_baseline_batch_membership():
    from vlm.data.data_arguments import DataArguments
    from vlm.data.energon_dataset import VLMBucketedChatTaskEncoder

    baseline = object.__new__(VLMBucketedChatTaskEncoder)
    baseline.data_args = DataArguments()
    baseline.length_buckets = [512, 768, 1024, 1536]
    baseline.batch_token_budget = 8000
    query = object.__new__(VLMBucketedChatTaskEncoder)
    query.data_args = DataArguments(learnable_query_enabled=True, learnable_query_num_query=64)
    query.length_buckets = [576, 832, 1088, 1600]
    query.batch_token_budget = 8640
    for length, bucket, batch_size in [
        (511, 0, 15),
        (512, 0, 15),
        (513, 1, 10),
        (768, 1, 10),
        (769, 2, 7),
        (1024, 2, 7),
        (1025, 3, 5),
        (1536, 3, 5),
        (1537, 4, 2),
        (3000, 4, 2),
    ]:
        ids = torch.ones(length - 255, dtype=torch.long)
        ids[0] = -200
        image = [(torch.zeros(256, 1), None, None, "image")]
        original = dict(input_ids=ids, image=image)
        added = dict(input_ids=torch.cat((ids[:1], torch.tensor([-202]), ids[1:])), image=image)
        assert baseline.batch_group_criterion(original) == (bucket, batch_size)
        assert query.batch_group_criterion(added) == (bucket, batch_size)
